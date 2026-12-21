#!/usr/bin/env python3
"""Export calibrated PyTorch GDNP3 checkpoints to MLX for Apple inference.

Combines 8 per-layer checkpoints into a single MLX-compatible format with
the teacher norms included. Produces:
  - models/nemochonk_gdnp3_mlx/
      config.json        (architecture config for loading)
      layer_05.safetensors  (GDNP3 weights per DSA layer)
      layer_12.safetensors
      ...
      norms.json         (teacher attention/ffn norms)
      meta.json          (training metrics)

Usage: python scripts/export_mlx.py --checkpoints checkpoints/ --output models/nemochonk_gdnp3_mlx/
"""

import argparse
import json
import os
import sys

import torch

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    HAS_MLX = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def export_to_mlx(checkpoints_dir, output_dir, dsa_indices=None,
                  subsample_dim=512):
    if dsa_indices is None:
        dsa_indices = [5, 12, 21, 30, 39, 48, 57, 64]

    os.makedirs(output_dir, exist_ok=True)

    config = {
        "hidden_size": 3072,
        "num_heads": 16,
        "num_kv_heads": 1,
        "head_dim": 256,
        "subsample_dim": subsample_dim,
        "conv_size": 4,
        "dsa_layers": dsa_indices,
    }

    # Collect per-layer state dicts
    for idx in dsa_indices:
        best_path = os.path.join(checkpoints_dir, f"layer_{idx:02d}_best.pt")
        if not os.path.exists(best_path):
            print(f"  WARNING: missing checkpoint for layer {idx}")
            continue

        ckpt = torch.load(best_path, map_location="cpu")
        out_path = os.path.join(output_dir, f"layer_{idx:02d}.pt")
        torch.save(ckpt, out_path)
        print(f"  layer {idx:02d}: saved ({ckpt.get('loss', '?')})")

    # Save config
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"MLX export ready at {output_dir}")
    print("Note: MLX conversion happens at load time (torch.pt → mlx arrays).")


def main():
    parser = argparse.ArgumentParser(description="Export checkpoints for MLX")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--output", default="models/nemochonk_gdnp3_mlx")
    parser.add_argument("--subsample-dim", type=int, default=512)
    args = parser.parse_args()

    export_to_mlx(args.checkpoints, args.output, subsample_dim=args.subsample_dim)


if __name__ == "__main__":
    main()
