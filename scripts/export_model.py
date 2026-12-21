#!/usr/bin/env python3
"""Export combined GDNP3-grafted model from per-layer checkpoints.

Merges all 8 calibrated GDNP3 layers into a single model file for inference/eval.
Only saves GDNP3-specific params (inherited q/k/v/o + trained decay/gate/conv).
Total export size: ~8 layers × 157MB = ~1.3GB (far smaller than original 42GB).

Usage: python scripts/export_model.py --checkpoints checkpoints/ --output models/nemochonk_gdnp3.pt
"""

import argparse
import json
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nemochonk_model import DSALayerWrapper, GDNP3LayerWrapper


def export_grafted_model(
    checkpoints_dir: str,
    config_path: str,
    weights_dir: str,
    output_path: str,
    dsa_indices: list[int] | None = None,
    subsample_dim: int = 512,
):
    """Export the full grafted model as a single file.

    Structure: {
        "config": {model config},
        "layers": {
            "05": {student_state_dict},
            "12": {student_state_dict},
            ...
        },
        "teacher_norms": {attention_norm, ffn_norm for each layer},
    }
    """
    if dsa_indices is None:
        dsa_indices = [5, 12, 21, 30, 39, 48, 57, 64]

    with open(config_path) as f:
        config = json.load(f)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    export_data = {
        "config": config,
        "dsa_indices": dsa_indices,
        "subsample_dim": subsample_dim,
        "layers": {},
        "teacher_norms": {},
    }

    for idx in dsa_indices:
        # Load best checkpoint
        best_path = os.path.join(checkpoints_dir, f"layer_{idx:02d}_best.pt")
        if not os.path.exists(best_path):
            print(f"  WARNING: No checkpoint for layer {idx}, skipping")
            continue

        ckpt = torch.load(best_path, map_location="cpu")
        export_data["layers"][f"{idx:02d}"] = {
            "student_state_dict": {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)},
            "loss": ckpt.get("loss", 0),
            "step": ckpt.get("step", 0),
        }

        # Also load teacher norms (attention_norm, ffn_norm)
        teacher = DSALayerWrapper(idx, {
            "dim": config["dim"],
            "n_heads": config["n_heads"],
            "n_kv_heads": config["n_kv_heads"],
            "head_dim": config["head_dim"],
        }, weights_dir)

        export_data["teacher_norms"][f"{idx:02d}"] = {
            "attention_norm": teacher.attention_norm.weight.data.cpu(),
            "ffn_norm": teacher.ffn_norm.weight.data.cpu(),
        }
        del teacher

    # Save
    torch.save(export_data, output_path)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Exported {len(export_data['layers'])} layers to {output_path} ({size_mb:.1f} MB)")

    # Also save a lightweight metadata file
    meta = {
        "source": "NemoChonk Nano 95B-A7B → GDNP3 graft",
        "dsa_layers": dsa_indices,
        "subsample_dim": subsample_dim,
        "layers": {
            k: {"loss": v["loss"], "step": v["step"]}
            for k, v in export_data["layers"].items()
        },
    }
    meta_path = output_path.replace(".pt", "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata: {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Export GDNP3-grafted model")
    parser.add_argument("--checkpoints", default="checkpoints", help="Checkpoints directory")
    parser.add_argument("--params", required=True, help="Path to params.json")
    parser.add_argument("--weights", required=True, help="Path to weights directory")
    parser.add_argument("--output", default="models/nemochonk_gdnp3.pt", help="Output path")
    parser.add_argument("--subsample-dim", type=int, default=512)
    parser.add_argument("--layers", type=int, nargs="+",
                        default=[5, 12, 21, 30, 39, 48, 57, 64])
    args = parser.parse_args()

    export_grafted_model(
        args.checkpoints, args.params, args.weights, args.output,
        args.layers, args.subsample_dim,
    )


if __name__ == "__main__":
    main()
