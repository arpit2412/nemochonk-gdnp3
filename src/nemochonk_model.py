"""Minimal NemoChonk model wrapper for GDNP3 grafting.

Instead of trying to replicate the full Mistral architecture (GDP recurrence,
MoE routing, wide residuals, MTP), this takes a pragmatic approach:

1. Load the original model weights as frozen tensors
2. Identify DSA layers and extract their attention weights
3. Replace DSA attention with GDNP3 (inherit q/k/v/o, train GDNP3 params)
4. For calibration: run teacher (DSA) forward, train student (GDNP3) to match

This sidesteps the need for a full model implementation.
"""

from __future__ import annotations

import json
import math
import os
import gc
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors


# ---------------------------------------------------------------------------
# Simple layer components (enough for calibration)  
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * rms).type_as(x) * self.weight


def precompute_freqs_cis(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(xq, xk, freqs_cis):
    """Apply RoPE: xq, xk [B,T,H,head_dim], freqs_cis [T, head_dim//2] complex."""
    # Reshape to complex: last dim split into real/imag pairs
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 2)
    xq_c = torch.view_as_complex(xq_)   # [B,T,H,head_dim//2]
    xk_c = torch.view_as_complex(xk_)
    # freqs_cis: [T, head_dim//2] -> [1, T, 1, head_dim//2]
    freqs = freqs_cis.unsqueeze(0).unsqueeze(2)
    xq_out = torch.view_as_real(xq_c * freqs).flatten(-2)
    xk_out = torch.view_as_real(xk_c * freqs).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


# ---------------------------------------------------------------------------
# DSA Layer Wrapper (teacher, frozen)
# ---------------------------------------------------------------------------

class DSALayerWrapper(nn.Module):
    """Loads a single DSA attention layer from the model shards.

    Provides: forward pass that matches the original for distillation.
    All params frozen.
    """

    def __init__(self, layer_idx: int, config: dict, weights_dir: str):
        super().__init__()
        self.layer_idx = layer_idx
        dim = config["dim"]
        n_heads = config["n_heads"]
        n_kv_heads = config["n_kv_heads"]
        head_dim = config["head_dim"]

        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim

        # Attention projections
        self.wq = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, dim, bias=False)

        # Norms
        self.attention_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)

        # Load weights from shards
        self._load_weights(weights_dir)

        # Freeze
        for p in self.parameters():
            p.requires_grad_(False)

    def _load_weights(self, weights_dir: str):
        """Load DSA attention weights from shards."""
        index_path = os.path.join(weights_dir, "consolidated.safetensors.index.json")
        with open(index_path) as f:
            index = json.load(f)

        weight_map = index["weight_map"]
        shard_files = sorted(set(weight_map.values()))
        prefix = f"layers.{self.layer_idx}."

        loaded = 0
        for shard_name in shard_files:
            shard_path = os.path.join(weights_dir, shard_name)
            if not os.path.exists(shard_path):
                continue
            shard = load_safetensors(shard_path)

            for name, tensor in shard.items():
                if not name.startswith(prefix):
                    continue
                local = name[len(prefix):]

                # Map Megatron → our param names
                if local == "attention_norm.weight":
                    self.attention_norm.weight.data = tensor.float()
                    loaded += 1
                elif local == "ffn_norm.weight":
                    self.ffn_norm.weight.data = tensor.float()
                    loaded += 1
                elif local == "attention.wq.weight" and name.endswith(".weight") and "qscale" not in name:
                    self.wq.weight.data = tensor.float()
                    loaded += 1
                elif local == "attention.wk.weight" and "qscale" not in name:
                    self.wk.weight.data = tensor.float()
                    loaded += 1
                elif local == "attention.wv.weight" and "qscale" not in name:
                    self.wv.weight.data = tensor.float()
                    loaded += 1
                elif local == "attention.wo.weight" and "qscale" not in name:
                    self.wo.weight.data = tensor.float()
                    loaded += 1

            del shard
            gc.collect()

        print(f"  DSA layer {self.layer_idx}: loaded {loaded}/6 weight groups")

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Original DSA attention forward (teacher)."""
        B, T, C = x.shape
        H = self.n_heads
        KV = self.n_kv_heads

        # Norm
        h = self.attention_norm(x)

        # Project QKV
        q = self.wq(h).view(B, T, H, self.head_dim)
        k = self.wk(h).view(B, T, KV, self.head_dim)
        v = self.wv(h).view(B, T, KV, self.head_dim)

        # RoPE
        q, k = apply_rotary_emb(q, k, freqs_cis)

        # GQA expand
        k = k.repeat_interleave(H // KV, dim=2)
        v = v.repeat_interleave(H // KV, dim=2)

        # Full softmax attention (the DSA sparse selection is an optimization;
        # for the teacher signal, full attention is more accurate)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
        if mask is not None:
            attn_weights = attn_weights + mask
        attn_weights = F.softmax(attn_weights, dim=-1)
        out = torch.matmul(attn_weights, v)
        out = out.reshape(B, T, -1)

        return self.wo(out)


# ---------------------------------------------------------------------------
# GDNP3 Grafted Layer
# ---------------------------------------------------------------------------

class GDNP3LayerWrapper(nn.Module):
    """DSA layer with attention replaced by GDNP3.

    Inherits q/k/v/o from teacher, adds GDNP3 recurrence params.
    Only GDNP3-specific params are trainable.
    """

    def __init__(self, teacher: DSALayerWrapper, subsample_dim: int = 512,
                 layer_idx: int = 0, beta_init: float = 0.5, lam_init: float = 0.9):
        super().__init__()
        from gdnp3 import GDNP3Attention

        self.layer_idx = layer_idx
        self.attention_norm = teacher.attention_norm  # Shared, frozen
        self.ffn_norm = teacher.ffn_norm              # Shared, frozen

        # Create GDNP3 mixer and inherit q/k/v/o
        self.attention = GDNP3Attention(
            hidden_size=teacher.dim,
            num_heads=teacher.n_heads,
            num_key_value_heads=teacher.n_kv_heads,
            head_dim=teacher.head_dim,
            subsample_dim=subsample_dim,
            layer_idx=layer_idx,
            beta_init=beta_init,
            lam_init=lam_init,
        )
        self.attention.inherit_from_attention(teacher)

        # Freeze inherited weights, unfreeze GDNP3 params
        for name, p in self.attention.named_parameters():
            p.requires_grad = any(k in name for k in [
                "W_lam", "W_beta", "A_log", "dt_bias",
                "v_conv", "g_proj", "q_norm", "k_norm",
            ])

        self.attention_norm.requires_grad_(False)
        self.ffn_norm.requires_grad_(False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.attention_norm(x)
        attn_out, _ = self.attention(h, mask)
        return attn_out


# ---------------------------------------------------------------------------
# Per-layer calibration trainer
# ---------------------------------------------------------------------------

def calibrate_layer(
    teacher: DSALayerWrapper,
    student: GDNP3LayerWrapper,
    calibration_inputs: list[torch.Tensor],
    steps: int = 1000,
    lr: float = 1e-3,
    device: str = "mps",
    log_every: int = 100,
    save_dir: str | None = None,
    logger=None,
) -> dict:
    """Train GDNP3 student to match DSA teacher on calibration inputs.

    Only GDNP3-specific params are trained. Uses MSE + cosine loss.
    If logger is provided, logs metrics per step.
    """
    teacher = teacher.to(device).eval()
    student = student.to(device).train()

    # Only train GDNP3 params
    trainable = [p for p in student.parameters() if p.requires_grad]
    print(f"  Trainable params: {sum(p.numel() for p in trainable):,}")

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=steps // 4, T_mult=2, eta_min=lr * 1e-2,
    )

    losses = []
    best_loss = float("inf")
    step = 0

    # Precompute freqs for longest sequence
    max_len = max(inp.shape[1] for inp in calibration_inputs)
    freqs_cis_full = precompute_freqs_cis(teacher.head_dim, max_len)

    while step < steps:
        for x in calibration_inputs:
            if step >= steps:
                break
            x = x.to(device)
            B, T, _ = x.shape
            freqs = freqs_cis_full[:T].to(device)

            # Teacher forward
            with torch.no_grad():
                teacher_out = teacher(x, freqs)

            # Student forward
            student_out = student(x, freqs)

            # MSE loss + cosine alignment (drives scale AND direction)
            mse = F.mse_loss(student_out, teacher_out)
            cos_sim = F.cosine_similarity(
                student_out.reshape(-1, student_out.shape[-1]),
                teacher_out.reshape(-1, teacher_out.shape[-1]),
                dim=-1,
            ).mean()
            loss = mse + 0.5 * (1.0 - cos_sim)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()

            losses.append(loss.item())
            self_cos = cos_sim.item()
            if loss.item() < best_loss:
                best_loss = loss.item()
                if save_dir:
                    ckpt = {
                        "student_state_dict": student.state_dict(),
                        "loss": loss.item(),
                        "step": step,
                        "layer_idx": student.layer_idx,
                        "subsample_dim": student.attention.subsample_dim,
                    }
                    torch.save(ckpt,
                               os.path.join(save_dir, f"layer_{student.layer_idx:02d}_best.pt"))

            step += 1
            self_cos = cos_sim.item()
            if logger:
                logger.log({
                    f"layer_{student.layer_idx:02d}/loss": loss.item(),
                    f"layer_{student.layer_idx:02d}/mse": mse.item(),
                    f"layer_{student.layer_idx:02d}/cos_sim": self_cos,
                }, step=step)
            if step % log_every == 0:
                avg = sum(losses[-50:]) / len(losses[-50:])
                print(f"    step {step:4d}/{steps} | loss: {avg:.6f} | cos: {self_cos:.4f} | best: {best_loss:.6f}")

            del x, teacher_out, student_out, loss

    if save_dir:
        ckpt = {
            "student_state_dict": student.state_dict(),
            "loss": losses[-1] if losses else 0,
            "step": step,
            "layer_idx": student.layer_idx,
            "subsample_dim": student.attention.subsample_dim,
        }
        torch.save(ckpt,
                   os.path.join(save_dir, f"layer_{student.layer_idx:02d}_last.pt"))

    return {"layer_idx": student.layer_idx, "best_loss": best_loss,
            "final_loss": losses[-1] if losses else 0, "steps": step}


# ---------------------------------------------------------------------------
# Main calibration pipeline
# ---------------------------------------------------------------------------

def calibrate_all_layers(
    config_path: str,
    weights_dir: str,
    dsa_indices: list[int],
    calibration_data: list[torch.Tensor],
    subsample_dim: int = 512,
    steps: int = 1000,
    lr: float = 1e-3,
    device: str = "mps",
    save_dir: str = "checkpoints",
) -> list[dict]:
    """Calibrate all DSA layers: teacher → GDNP3 student."""
    with open(config_path) as f:
        config = json.load(f)

    os.makedirs(save_dir, exist_ok=True)
    all_metrics = []

    for idx in dsa_indices:
        print(f"\n{'='*60}")
        print(f"Layer {idx}: Loading teacher DSA, creating GDNP3 student...")
        print(f"{'='*60}")

        # Load teacher
        teacher = DSALayerWrapper(idx, config, weights_dir)
        # Create student
        student = GDNP3LayerWrapper(teacher, subsample_dim=subsample_dim, layer_idx=idx)

        # Calibrate
        metrics = calibrate_layer(
            teacher, student,
            calibration_inputs=calibration_data,
            steps=steps, lr=lr, device=device,
            save_dir=save_dir,
        )
        all_metrics.append(metrics)

        del teacher, student
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    # Save metrics
    import json as _json
    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        _json.dump(all_metrics, f, indent=2)

    return all_metrics
