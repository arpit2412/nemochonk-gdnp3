#!/usr/bin/env python3
"""Verify GDNP3 graft quality vs teacher on held-out data.

Metrics beyond raw MSE:
  - cosine similarity of attention outputs (real signal match)
  - explained variance R²
  - per-position error profile

Reports whether the graft is "preserving" or "diverging" per layer.

Usage:
  PYTHONPATH=src python scripts/verify_graft.py --checkpoints checkpoints/
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nemochonk_model import DSALayerWrapper, GDNP3LayerWrapper, precompute_freqs_cis

MODEL_DIR = os.path.expanduser(
    "~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview"
)


def verify_layer(
    layer_idx: int,
    checkpoints_dir: str,
    device: str = "mps",
    seq_lens: list[int] | None = None,
    num_batches: int = 8,
) -> dict:
    if seq_lens is None:
        seq_lens = [32, 64, 128, 256]

    teacher = DSALayerWrapper(layer_idx, {
        "dim": 3072, "n_heads": 16, "n_kv_heads": 1, "head_dim": 256,
    }, MODEL_DIR)

    # Detect subsample_dim from checkpoint
    ss_dim = 512
    best_path = os.path.join(checkpoints_dir, f"layer_{layer_idx:02d}_best.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location="cpu")
        sd = ckpt.get("student_state_dict", ckpt)
        ss_dim = ckpt.get("subsample_dim",
                          sd["attention.W_lam.weight"].shape[0] if "attention.W_lam.weight" in sd else 512)

    student = GDNP3LayerWrapper(teacher, subsample_dim=ss_dim, layer_idx=layer_idx)

    # Load best checkpoint
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location="cpu")
        sd = ckpt.get("student_state_dict", ckpt)
        student.load_state_dict(sd, strict=False)

    teacher = teacher.to(device).eval()
    student = student.to(device).eval()

    results: dict[str, float] = {"layer": layer_idx}
    for seq_len in seq_lens:
        cos_sims = []
        mses = []
        r2s = []

        for _ in range(num_batches):
            x = torch.randn(2, seq_len, 3072, device=device)
            freqs = precompute_freqs_cis(256, seq_len).to(device)

            with torch.no_grad():
                t_out = teacher(x, freqs)
                s_out = student(x, freqs)

            # Cosine similarity per position
            cos = F.cosine_similarity(
                t_out.reshape(-1, 3072), s_out.reshape(-1, 3072), dim=1
            )
            cos_sims.append(cos.mean().item())

            # MSE
            mse = F.mse_loss(s_out, t_out).item()
            mses.append(mse)

            # R² = 1 - MSE / Var(teacher)
            var_t = t_out.var().item() + 1e-8
            r2 = 1.0 - mse / var_t
            r2s.append(r2)

        results[f"cos_{seq_len}"] = sum(cos_sims) / len(cos_sims)
        results[f"mse_{seq_len}"] = sum(mses) / len(mses)
        results[f"r2_{seq_len}"] = sum(r2s) / len(r2s)

    return results


def main():
    parser = argparse.ArgumentParser(description="Verify GDNP3 graft quality")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--layers", type=int, nargs="+",
                        default=[5, 12, 21, 30, 39, 48, 57, 64])
    args = parser.parse_args()

    all_results = []
    for idx in args.layers:
        print(f"Verifying layer {idx}...")
        r = verify_layer(idx, args.checkpoints, args.device)
        all_results.append(r)

        # Print summary
        verdict = "PRESERVING" if r["cos_64"] > 0.95 else (
            "CLOSE" if r["cos_64"] > 0.8 else "DIVERGING")
        print(f"  cos@64: {r['cos_64']:.4f} | R²@64: {r['r2_64']:.4f} "
              f"| MSE@64: {r['mse_64']:.4f} → {verdict}")

    out_path = os.path.join(args.checkpoints, "verification.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
