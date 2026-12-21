"""Memory-efficient weight loader for Mistral NemoChonk Nano.

Weights are stored as bf16 in safetensors shards (4 shards, ~42GB total).
The .qscale_weight entries are training-metadata only — weights are full bf16.

Strategy: read shards one at a time, map Megatron names to our model structure,
assign weights, free shard. Fits in 64GB MacBook RAM.
"""

from __future__ import annotations

import json
import gc
import os
from typing import Optional

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors


def _megatron_to_local(name: str) -> str | None:
    """Map Megatron weight name to our model parameter name.

    Most names map directly (layers.{i}.attention.wq.weight → same).
    Some need translation:
      - layers.{i}.ffn.ffn.w1.weight → layers.{i}.feed_forward.w1.weight
      - layers.{i}.shared_experts.* → layers.{i}.feed_forward.shared_expert.*
      - layers.{i}.attention_connection.* → skip (wide residual, not implemented yet)
      - layers.{i}.ffn_connection.* → skip
      - layers.{i}.attention.indexer.* → skip (DSA indexer, removed in graft)
      - layers.{i}.attention.decay.* → GDP-specific (keep as-is)
      - layers.{i}.router_biases → layers.{i}.feed_forward.router.bias
      - *.qscale_weight → skip (metadata)
    """
    if name.endswith(".qscale_weight"):
        return None
    if ".indexer." in name:
        return None
    if "_connection" in name:
        return None  # Skip wide residual connections

    # Translate FFN naming
    name = name.replace(".ffn.ffn.", ".feed_forward.")
    name = name.replace(".shared_experts.", ".feed_forward.shared_expert.")
    name = name.replace(".router_biases", ".feed_forward.router.bias")

    # GDP-specific: keep as-is (decay.A_log, k_conv1d.weight, etc.)
    return name


def _get_layer_index(name: str) -> int | None:
    """Extract layer index from a Megatron weight name.

    'layers.5.attention.wq.weight' -> 5
    'tok_embeddings.weight' -> None
    'norm.weight' -> None
    """
    if not name.startswith("layers."):
        return None
    parts = name.split(".")
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except (ValueError, IndexError):
        return None


def load_weights_sharded(
    model: nn.Module,
    weights_dir: str,
    device: str = "mps",
    max_layer: int | None = None,
) -> int:
    """Load all weights from safetensors shards into the model.

    Args:
        model: NemoChonkForCausalLM instance with layers already created
        weights_dir: directory containing consolidated-*.safetensors + index.json
        device: torch device (mps, cpu)
        max_layer: if set, only load layers 0..max_layer (memory saving)

    Returns:
        Number of weights successfully assigned
    """
    index_path = os.path.join(weights_dir, "consolidated.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)

    weight_map = index["weight_map"]
    shard_files = sorted(set(weight_map.values()))
    param_map = dict(model.named_parameters())
    buffer_map = dict(model.named_buffers())

    # Build reverse map: our param name -> Megatron name
    print(f"Loading from {len(shard_files)} shards (max_layer={max_layer})...")
    assigned = 0
    skipped = 0

    for shard_name in shard_files:
        shard_path = os.path.join(weights_dir, shard_name)
        if not os.path.exists(shard_path):
            print(f"  SKIP {shard_name}: not found")
            continue

        print(f"  Loading {shard_name} ...", end=" ", flush=True)
        try:
            shard = load_safetensors(shard_path)
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        assigned_in_shard = 0
        for meg_name, tensor in shard.items():
            # Layer filter
            layer_idx = _get_layer_index(meg_name)
            if max_layer is not None and layer_idx is not None and layer_idx > max_layer:
                continue

            # Map name
            local_name = _megatron_to_local(meg_name)
            if local_name is None:
                continue

            # Assign to parameter or buffer
            if local_name in param_map:
                param = param_map[local_name]
                try:
                    param.data = tensor.to(device=device, dtype=param.dtype)
                    assigned_in_shard += 1
                except RuntimeError:
                    pass  # Shape mismatch
            elif local_name in buffer_map:
                buffer = buffer_map[local_name]
                try:
                    buffer.data = tensor.to(device=device, dtype=buffer.dtype)
                    assigned_in_shard += 1
                except RuntimeError:
                    pass
            else:
                skipped += 1

        print(f"{assigned_in_shard} weights")
        assigned += assigned_in_shard
        del shard
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    print(f"Assigned {assigned} weights, skipped {skipped}")
    return assigned
