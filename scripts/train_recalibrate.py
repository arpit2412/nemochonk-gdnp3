#!/usr/bin/env python3
"""Layer-wise recalibration training for GDNP3 graft on MacBook (MPS).

Strategy:
  - Process one DSA layer at a time to fit in 64GB RAM
  - Teacher = original DSA attention → frozen
  - Student = GDNP3 attention → train W_lam, W_beta, A_log, dt_bias, conv, gate
  - Loss = MSE(student_output, teacher_output) + KL on last-token logits
  - Calibration data = WikiText-2 (or any text corpus)
  - Checkpoints: keep best + last 3 per layer, then combine

Usage:
  python scripts/train_recalibrate.py \
    --params params.json --weights ~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview \
    --output checkpoints/ --data data/wikitext-2-raw/ --steps 1000 --batch-size 4 --seq-len 2048
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import gc
import shutil
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gdnp3 import GDNP3Attention
from model import NemoChonkForCausalLM, DSAAttention


# ---------------------------------------------------------------------------
# Calibration dataset
# ---------------------------------------------------------------------------

class TextDataset(Dataset):
    """Simple text dataset for calibration. Reads raw text and tokenizes."""

    def __init__(self, data_path: str, seq_len: int = 2048):
        self.seq_len = seq_len
        self.data: list[torch.Tensor] = []

        # Read all text files
        path = Path(data_path)
        if path.is_file():
            files = [path]
        else:
            files = sorted(path.glob("*.train*")) or sorted(path.glob("*"))

        raw = ""
        for f in files[:1]:  # Just use first file for calibration
            with open(f, encoding="utf-8", errors="replace") as fh:
                raw += fh.read()

        # Simple character-level encoding as placeholder
        # In production: use Mistral's tekken tokenizer
        self.vocab = sorted(set(raw))
        self.char_to_id = {c: i for i, c in enumerate(self.vocab)}
        ids = [self.char_to_id[c] for c in raw if c in self.char_to_id]

        # Chunk into seq_len windows
        for i in range(0, len(ids) - seq_len, seq_len // 2):
            chunk = ids[i:i + seq_len]
            if len(chunk) == seq_len:
                self.data.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 4
    seq_len: int = 2048
    lr: float = 1e-3
    lr_min: float = 1e-5
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    log_every: int = 50
    save_every: int = 200
    device: str = "mps"
    subsample_dim: int = 512
    max_checkpoints: int = 5  # best 2 + last 3
    use_amp: bool = False  # MPS doesn't support AMP well


class LayerRecalibrator:
    """Recalibrates a single DSA layer: teacher -> student distillation."""

    def __init__(self, config: TrainConfig):
        self.config = config
        self.device = torch.device(config.device if torch.backends.mps.is_available() else "cpu")
        print(f"Device: {self.device}")

    def _get_layer_inputs(
        self,
        model: NemoChonkForCausalLM,
        layer_idx: int,
        dataloader: DataLoader,
        num_batches: int = 10,
    ) -> list[torch.Tensor]:
        """Run forward pass through layers 0..layer_idx-1 and collect inputs to layer_idx."""
        model.eval()
        model = model.to(self.device)
        inputs = []

        freqs_cis = model.freqs_cis[:self.config.seq_len].to(self.device)
        causal_mask = torch.triu(
            torch.full((self.config.seq_len, self.config.seq_len), float("-inf"), device=self.device),
            diagonal=1,
        )

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if batch_idx >= num_batches:
                    break
                batch = batch.to(self.device)
                B, T = batch.shape
                if T > self.config.seq_len:
                    batch = batch[:, :self.config.seq_len]

                h = model.tok_embeddings(batch)
                mask = causal_mask[:T, :T] if T <= self.config.seq_len else causal_mask

                for i, layer in enumerate(model.layers):
                    h = layer(h, freqs_cis[:T], mask)
                    if i == layer_idx - 1:
                        # h is the input to layer_idx
                        break

                if layer_idx == 0:
                    h = model.tok_embeddings(batch)

                inputs.append(h.cpu())
                del h, batch
                gc.collect()
                if self.device.type == "mps":
                    torch.mps.empty_cache()

        return inputs

    def recalibrate_layer(
        self,
        model: NemoChonkForCausalLM,
        layer_idx: int,
        dataloader: DataLoader,
        output_dir: str,
    ) -> dict:
        """Recalibrate one DSA layer. Returns training metrics."""
        print(f"\n{'='*60}")
        print(f"Recalibrating layer {layer_idx}")
        print(f"{'='*60}")

        layer = model.layers[layer_idx]
        dsa_attn = layer.attention

        if not isinstance(dsa_attn, DSAAttention):
            print(f"  Layer {layer_idx}: not a DSA layer, skipping")
            return {}

        # Collect inputs once
        print("  Collecting layer inputs...")
        inputs = self._get_layer_inputs(model, layer_idx, dataloader, num_batches=20)

        # Create GDNP3 student
        cfg = model._config
        student = GDNP3Attention(
            hidden_size=cfg["dim"],
            num_heads=cfg["n_heads"],
            num_key_value_heads=cfg["n_kv_heads"],
            head_dim=cfg["head_dim"],
            subsample_dim=self.config.subsample_dim,
            layer_idx=layer_idx,
        )
        student.inherit_from_attention(dsa_attn)
        student = student.to(self.device)

        # Teacher (frozen)
        teacher = dsa_attn
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        # Only train GDNP3-specific params
        trainable_params = []
        for name, param in student.named_parameters():
            if any(k in name for k in ["W_lam", "W_beta", "A_log", "dt_bias",
                                         "v_conv", "g_proj", "q_norm", "k_norm"]):
                param.requires_grad_(True)
                trainable_params.append(param)
            else:
                param.requires_grad_(False)

        print(f"  Trainable params: {sum(p.numel() for p in trainable_params):,}")

        # Optimizer
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.cosine_decay_restarts(
            optimizer, self.config.steps, t_mult=2, eta_min=self.config.lr_min,
        )

        # Training loop
        freqs_cis = model.freqs_cis[:self.config.seq_len].to(self.device)

        best_loss = float("inf")
        losses = []
        start_time = time.time()

        step = 0
        while step < self.config.steps:
            for h in inputs:
                if step >= self.config.steps:
                    break

                h = h.to(self.device)
                B, T, C = h.shape

                # Teacher forward
                with torch.no_grad():
                    teacher_out = teacher(h, freqs_cis[:T])
                    if isinstance(teacher_out, tuple):
                        teacher_out = teacher_out[0]

                # Student forward
                student_out = student(h, freqs_cis[:T])
                if isinstance(student_out, tuple):
                    student_out = student_out[0]

                # MSE loss
                loss = F.mse_loss(student_out, teacher_out)

                # Backward
                optimizer.zero_grad()
                loss.backward()

                if self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.config.grad_clip)

                optimizer.step()
                scheduler.step()

                losses.append(loss.item())
                step += 1

                if step % self.config.log_every == 0:
                    avg_loss = sum(losses[-50:]) / len(losses[-50:])
                    elapsed = time.time() - start_time
                    print(f"  step {step:4d}/{self.config.steps} | loss: {avg_loss:.6f} | "
                          f"lr: {scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s")

                if step % self.config.save_every == 0 and step > 0:
                    self._save_checkpoint(student, optimizer, step, loss.item(),
                                          output_dir, layer_idx)

                if loss.item() < best_loss:
                    best_loss = loss.item()
                    self._save_checkpoint(student, optimizer, step, loss.item(),
                                          output_dir, layer_idx, is_best=True)

                del h, teacher_out, student_out, loss
                gc.collect()
                if self.device.type == "mps":
                    torch.mps.empty_cache()

        # Final save
        self._save_checkpoint(student, optimizer, step, losses[-1] if losses else 0,
                              output_dir, layer_idx, is_last=True)

        elapsed = time.time() - start_time
        metrics = {
            "layer_idx": layer_idx,
            "steps": step,
            "best_loss": best_loss,
            "final_loss": losses[-1] if losses else 0,
            "time_seconds": elapsed,
        }
        print(f"  Done. Best loss: {best_loss:.6f}, time: {elapsed/60:.1f}m")
        return metrics

    def _save_checkpoint(
        self,
        student: GDNP3Attention,
        optimizer: torch.optim.Optimizer,
        step: int,
        loss: float,
        output_dir: str,
        layer_idx: int,
        is_best: bool = False,
        is_last: bool = False,
    ):
        """Save student state dict with pruning management."""
        os.makedirs(output_dir, exist_ok=True)

        ckpt = {
            "student_state_dict": {k: v.cpu() for k, v in student.state_dict().items()},
            "optimizer_state_dict": {k: v for k, v in optimizer.state_dict().items()},
            "step": step,
            "loss": loss,
            "layer_idx": layer_idx,
            "subsample_dim": student.subsample_dim,
        }

        if is_best:
            path = os.path.join(output_dir, f"layer_{layer_idx:02d}_best.pt")
        elif is_last:
            path = os.path.join(output_dir, f"layer_{layer_idx:02d}_last.pt")
        else:
            path = os.path.join(output_dir, f"layer_{layer_idx:02d}_step_{step:04d}.pt")

        torch.save(ckpt, path)
        print(f"    Saved: {path}")

        # Prune old checkpoints, keep best + last 3
        self._prune_checkpoints(output_dir, layer_idx)

    def _prune_checkpoints(self, output_dir: str, layer_idx: int):
        """Keep only best + last 3 checkpoints per layer."""
        prefix = f"layer_{layer_idx:02d}_"
        all_ckpts = sorted(
            [f for f in os.listdir(output_dir) if f.startswith(prefix) and f.endswith(".pt")],
            key=lambda x: os.path.getmtime(os.path.join(output_dir, x)),
        )
        # Keep best, last, and up to 3 most recent
        keep = set()
        for ckpt in all_ckpts:
            if "best" in ckpt or "last" in ckpt:
                keep.add(ckpt)
        for ckpt in all_ckpts[-3:]:
            keep.add(ckpt)

        for ckpt in all_ckpts:
            if ckpt not in keep:
                os.remove(os.path.join(output_dir, ckpt))


# ---------------------------------------------------------------------------
# S3 sync
# ---------------------------------------------------------------------------

def sync_to_s3(local_dir: str, s3_bucket: str, s3_prefix: str = ""):
    """Sync best + last checkpoints to S3 with proper organisation."""
    import subprocess

    target = f"s3://{s3_bucket}/{s3_prefix}" if s3_prefix else f"s3://{s3_bucket}"
    print(f"Syncing {local_dir} -> {target}")

    # Only sync checkpoint files (not optimizer states for old ones)
    subprocess.run(
        ["aws", "s3", "sync", local_dir, target,
         "--exclude", "*", "--include", "*best.pt", "--include", "*last.pt",
         "--size-only"],
        check=True,
    )
    print("Sync complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Recalibrate GDNP3 graft on MacBook")
    parser.add_argument("--params", required=True, help="Path to params.json")
    parser.add_argument("--weights", required=True, help="Path to model weights directory")
    parser.add_argument("--output", default="checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--data", default="data/wikitext-2-raw", help="Calibration data path")
    parser.add_argument("--steps", type=int, default=1000, help="Training steps per layer")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--subsample-dim", type=int, default=512)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--s3-bucket", help="S3 bucket for checkpoint sync")
    parser.add_argument("--s3-prefix", default="nemochonk-gdnp3/checkpoints")
    parser.add_argument("--layers", type=int, nargs="+",
                        default=[5, 12, 21, 30, 39, 48, 57, 64],
                        help="DSA layer indices to recalibrate")
    args = parser.parse_args()

    config = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        device=args.device,
        subsample_dim=args.subsample_dim,
    )

    # Setup
    os.makedirs(args.output, exist_ok=True)

    # Dataset
    dataset = TextDataset(args.data, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            drop_last=True, num_workers=0)

    # Build model (structure only, weights loaded lazily)
    print("Building model...")
    model = NemoChonkForCausalLM(args.params, args.weights)
    model._init_layer_structure()

    # Load only the weights we need (embedding + layers up to max DSA index)
    max_layer = max(args.layers) if args.layers else 64
    print(f"Loading weights for layers 0..{max_layer}...")
    model.load_weights(device=args.device)

    # Graft: replace DSA layers with GDNP3 (init only, weights inherited)
    print("Grafting DSA -> GDNP3...")
    model.graft_gdnp3(args.layers, subsample_dim=args.subsample_dim)
    # But we want the teacher to still be DSA for distillation
    # Re-load DSA layers as teachers (we'll swap per-layer during training)

    # Recalibrate each layer
    recalibrator = LayerRecalibrator(config)
    all_metrics = []

    for layer_idx in args.layers:
        # Re-load original DSA for this layer (teacher)
        # The graft replaced all at once; for this layer, we need teacher
        # Strategy: reload the DSA weights for this layer
        model._reload_dsa_layer(layer_idx)

        metrics = recalibrator.recalibrate_layer(model, layer_idx, dataloader, args.output)
        all_metrics.append(metrics)

        # After training, keep the GDNP3 student in place
        # Load best checkpoint back
        best_path = os.path.join(args.output, f"layer_{layer_idx:02d}_best.pt")
        if os.path.exists(best_path):
            ckpt = torch.load(best_path, map_location="cpu")
            student = model.layers[layer_idx].attention
            student.load_state_dict(ckpt["student_state_dict"])
            print(f"  Loaded best checkpoint for layer {layer_idx}")

        gc.collect()
        if config.device == "mps":
            torch.mps.empty_cache()

    # Summary
    print("\n" + "=" * 60)
    print("Recalibration complete")
    print("=" * 60)
    for m in all_metrics:
        print(f"  Layer {m['layer_idx']:2d}: best_loss={m['best_loss']:.6f}, "
              f"steps={m['steps']}, time={m['time_seconds']/60:.1f}m")

    # Save metrics
    metrics_path = os.path.join(args.output, "recalibration_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"Metrics saved to {metrics_path}")

    # Sync to S3 if configured
    if args.s3_bucket:
        sync_to_s3(args.output, args.s3_bucket, args.s3_prefix)


if __name__ == "__main__":
    main()
