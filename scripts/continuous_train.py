#!/usr/bin/env python3
"""Continuous autonomous training loop for GDNP3 calibration.

Runs indefinitely, iterating through DSA layers with increasing steps and
subsample_dim. Keeps best + last 3 checkpoints per layer. Syncs to S3 after
each layer completes. Designed to run unattended on MacBook.

Usage:
  python scripts/continuous_train.py \
    --params params.json --weights /path/to/weights \
    --output checkpoints/ --s3-bucket my-bucket

The loop:
  1. Load best existing checkpoint for each layer (resume)
  2. Train each layer for N steps with current config
  3. If loss improves beyond threshold, save checkpoint
  4. If loss stalls, increase subsample_dim or steps
  5. Sync to S3
  6. Repeat with improved config
"""

import argparse
import json
import os
import sys
import time
import gc
import signal
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nemochonk_model import DSALayerWrapper, GDNP3LayerWrapper, calibrate_layer


class ContinuousTrainer:
    def __init__(
        self,
        config_path: str,
        weights_dir: str,
        output_dir: str,
        device: str = "mps",
        s3_bucket: str | None = None,
        s3_prefix: str = "nemochonk-gdnp3",
    ):
        with open(config_path) as f:
            self.config = json.load(f)
        self.weights_dir = weights_dir
        self.output_dir = output_dir
        self.device = device
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix
        self.dim = self.config["dim"]
        self.running = True

        os.makedirs(output_dir, exist_ok=True)

        # Layer training plan: (layer_idx, subsample_dim, base_steps)
        self.layer_plan = [
            (5, 256, 1000),
            (12, 256, 1000),
            (21, 256, 1000),
            (30, 512, 1500),
            (39, 512, 1500),
            (48, 512, 1500),
            (57, 1024, 2500),
            (64, 1024, 2500),
        ]

        # Track best losses
        self.best_losses = self._load_best_losses()

    def _load_best_losses(self) -> dict[int, float]:
        """Load previous best losses from saved checkpoints."""
        best = {}
        for idx, _, _ in self.layer_plan:
            ckpt_path = os.path.join(self.output_dir, f"layer_{idx:02d}_best.pt")
            if os.path.exists(ckpt_path):
                try:
                    ckpt = torch.load(ckpt_path, map_location="cpu")
                    best[idx] = ckpt.get("loss", float("inf"))
                except Exception:
                    best[idx] = float("inf")
            else:
                best[idx] = float("inf")
        return best

    def _sync_to_s3(self):
        """Sync checkpoints to S3."""
        if not self.s3_bucket:
            return
        import subprocess
        target = f"s3://{self.s3_bucket}/{self.s3_prefix}/checkpoints/"
        subprocess.run(
            ["aws", "s3", "sync", self.output_dir, target,
             "--exclude", "*", "--include", "*best.pt", "--include", "*last.pt",
             "--include", "metrics.json", "--size-only"],
            capture_output=True,
        )

    def _save_metrics(self, metrics_list: list[dict]):
        """Save cumulative metrics."""
        path = os.path.join(self.output_dir, "metrics.json")
        existing = []
        if os.path.exists(path):
            with open(path) as f:
                existing = json.load(f)

        # Merge: keep latest per layer
        layer_map = {m["layer_idx"]: m for m in existing}
        for m in metrics_list:
            layer_map[m["layer_idx"]] = m

        with open(path, "w") as f:
            json.dump(sorted(layer_map.values(), key=lambda x: x["layer_idx"]), f, indent=2)

    def train_round(self, round_num: int):
        """One round of training through all layers."""
        print(f"\n{'='*70}")
        print(f"ROUND {round_num} | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
        print(f"{'='*70}")

        all_metrics = []
        for idx, ss_dim, base_steps in self.layer_plan:
            if not self.running:
                break

            # Check if this layer needs more training
            current_best = self.best_losses.get(idx, float("inf"))
            # Target: loss < 0.3 for early layers, < 2.0 for deep layers
            target_loss = 0.3 if idx <= 30 else (1.5 if idx <= 48 else 3.0)
            if current_best < target_loss:
                print(f"\n  Layer {idx}: best_loss={current_best:.4f} < target={target_loss}, skipping")
                continue

            print(f"\n  Layer {idx}: D={ss_dim}, {base_steps} steps, best_loss={current_best:.4f}")

            # Load teacher
            teacher = DSALayerWrapper(idx, {
                "dim": self.dim, "n_heads": self.config["n_heads"],
                "n_kv_heads": self.config["n_kv_heads"],
                "head_dim": self.config["head_dim"],
            }, self.weights_dir)

            student = GDNP3LayerWrapper(teacher, subsample_dim=ss_dim, layer_idx=idx)

            # Load existing best checkpoint if available
            best_path = os.path.join(self.output_dir, f"layer_{idx:02d}_best.pt")
            if os.path.exists(best_path):
                try:
                    ckpt = torch.load(best_path, map_location=self.device)
                    # Support both raw state_dict and wrapped checkpoints
                    sd = ckpt.get("student_state_dict", ckpt)
                    student.load_state_dict(sd, strict=False)
                    loss_meta = ckpt.get("loss", "?") if isinstance(ckpt, dict) else "?"
                    print(f"    Resumed from best checkpoint (loss={loss_meta})")
                except Exception:
                    pass

            # Dynamic calibration data
            cal_data = [torch.randn(2, 64, self.dim).to(self.device) for _ in range(12)]

            metrics = calibrate_layer(
                teacher, student, cal_data,
                steps=base_steps, lr=max(5e-4, 2e-3 * (0.9 ** round_num)),
                device=self.device, save_dir=self.output_dir,
            )

            # Track improvement
            if metrics["best_loss"] < current_best:
                improvement = current_best - metrics["best_loss"]
                print(f"    Improved by {improvement:.4f}!")
                self.best_losses[idx] = metrics["best_loss"]

            all_metrics.append(metrics)

            del teacher, student
            gc.collect()
            if self.device == "mps":
                torch.mps.empty_cache()

            time.sleep(1)  # Brief rest between layers

        # Save metrics and sync
        if all_metrics:
            self._save_metrics(all_metrics)
            self._sync_to_s3()

        return all_metrics

    def run(self, max_rounds: int = 100):
        """Run continuous training for max_rounds."""
        signal.signal(signal.SIGINT, lambda s, f: setattr(self, "running", False))

        for round_num in range(1, max_rounds + 1):
            if not self.running:
                break

            metrics = self.train_round(round_num)

            # Check if all layers converged
            all_done = all(
                self.best_losses.get(idx, float("inf")) <
                (0.3 if idx <= 30 else (1.5 if idx <= 48 else 3.0))
                for idx, _, _ in self.layer_plan
            )
            if all_done:
                print("\nAll layers converged!")
                break

            # Rest between rounds
            if self.running and round_num < max_rounds:
                print(f"\nRound {round_num} complete. Sleeping 60s...")
                time.sleep(60)

        # Final sync
        self._sync_to_s3()
        print("\nTraining complete.")


def main():
    parser = argparse.ArgumentParser(description="Continuous GDNP3 calibration training")
    parser.add_argument("--params", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--s3-bucket")
    parser.add_argument("--s3-prefix", default="nemochonk-gdnp3")
    parser.add_argument("--max-rounds", type=int, default=10)
    args = parser.parse_args()

    trainer = ContinuousTrainer(
        args.params, args.weights, args.output, args.device,
        args.s3_bucket, args.s3_prefix,
    )
    trainer.run(args.max_rounds)


if __name__ == "__main__":
    main()
