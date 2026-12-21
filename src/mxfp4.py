"""MXFP4 block-quantized weight dequantization for Mistral NemoChonk.

The model stores weights in fp8_e4m3 with per-block (32-column) scales
stored as ue8m0 (unsigned 8-bit exponent, zero mantissa). Every linear
projection has a companion `.qscale_weight` of shape [out_features, num_blocks].

Block layout (from params.json):
  - qformat_weight: fp8_e4m3
  - qformat_act: fp8_e4m3
  - qscheme_weight: BLOCK
  - qscheme_act: BLOCK
  - block_size_in: 32 (columns per block)
  - block_size_out: 1 (rows per block)
  - use_ue8m0_for_qscales: true

ue8m0 format: 8-bit value v represents 2^(v-127) when v != 0, else 0.
This is the power-of-two scale for each block of columns.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional


# ---------------------------------------------------------------------------
# ue8m0 scale decoding
# ---------------------------------------------------------------------------

def ue8m0_to_float(ue8m0: torch.Tensor) -> torch.Tensor:
    """Convert uint8 ue8m0 scales to float32.

    ue8m0: unsigned 8-bit exponent with zero mantissa.
    value = 2^(bits - 127) when bits != 0, else 0.
    """
    u8 = ue8m0.to(torch.uint8)
    # For non-zero values, 2^(u8 - 127); zero maps to 0
    scale = torch.where(
        u8 == 0,
        torch.tensor(0.0, dtype=torch.float32, device=u8.device),
        2.0 ** (u8.float() - 127.0),
    )
    return scale


# ---------------------------------------------------------------------------
# Block-quantized linear layer (dequantize on load)
# ---------------------------------------------------------------------------

class DequantizedLinear(nn.Module):
    """Linear layer that dequantizes MXFP4 weights on load.

    The stored weight is fp8_e4m3 with ue8m0 per-block scales.
    We dequantize once to float32 (or bf16) and cache the result.
    Training: the dequantized weight is frozen; only bias (if any) is trainable.
    """

    def __init__(
        self,
        weight_fp8: torch.Tensor,
        qscale_ue8m0: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        block_size_in: int = 32,
        freeze: bool = True,
    ):
        super().__init__()
        out_features, in_features = weight_fp8.shape
        self.out_features = out_features
        self.in_features = in_features
        self.block_size_in = block_size_in
        self._frozen = freeze

        # Dequantize: weight = fp8_val * scale per block
        weight_fp32 = self._dequantize(weight_fp8, qscale_ue8m0, block_size_in)

        self.register_buffer("weight", weight_fp32)
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.float32))
        else:
            self.bias = None

    def _dequantize(
        self,
        weight_fp8: torch.Tensor,
        qscale_ue8m0: torch.Tensor,
        block_size_in: int,
    ) -> torch.Tensor:
        """Dequantize fp8_e4m3 weight with per-block ue8m0 scales to fp32.

        weight_fp8:  [out_features, in_features] in fp8_e4m3 (stored as uint8 or float32)
        qscale_ue8m0: [out_features, num_blocks] in ue8m0 (stored as uint8)
        Returns:      [out_features, in_features] in float32
        """
        out_f, in_f = weight_fp8.shape
        num_blocks = (in_f + block_size_in - 1) // block_size_in

        # Decode scales: [out_f, num_blocks] in float32
        scales = ue8m0_to_float(qscale_ue8m0)

        # Cast fp8 weight to float32
        w_fp32 = weight_fp8.float()

        # Expand scales to match weight shape
        scales_expanded = torch.repeat_interleave(
            scales, block_size_in, dim=1
        )[:, :in_f]

        return w_fp32 * scales_expanded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return nn.functional.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, frozen={self._frozen}"


# ---------------------------------------------------------------------------
# Safetensors loader for NemoChonk
# ---------------------------------------------------------------------------

def load_dequantized_weights(
    model_dir: str,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Load all weights from a NemoChonk safetensors directory, dequantizing MXFP4.

    Returns: dict[name] -> tensor (dequantized, on requested device/dtype)

    Handles:
      - Regular tensors (norms, biases, embeddings): loaded as-is
      - MXFP4-quantized weights (.weight + .qscale_weight): dequantized to float32
    """
    import json
    import os
    from safetensors.torch import load_file as load_safetensors

    index_path = os.path.join(model_dir, "consolidated.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)

    weight_map = index["weight_map"]
    shard_files = sorted(set(weight_map.values()))
    shard_dir = os.path.join(model_dir, "shards")
    if not os.path.exists(os.path.join(model_dir, shard_files[0])):
        shard_dir = model_dir

    all_weights: dict[str, torch.Tensor] = {}
    qscale_cache: dict[str, torch.Tensor] = {}  # name -> qscale

    # First pass: load everything into memory
    for shard_name in shard_files:
        shard_path = os.path.join(shard_dir, shard_name)
        if not os.path.exists(shard_path):
            shard_path = os.path.join(model_dir, shard_name)
        shard = load_safetensors(shard_path)
        for name, tensor in shard.items():
            all_weights[name] = tensor

    # Second pass: dequantize pairs (weight + qscale_weight -> single tensor)
    result: dict[str, torch.Tensor] = {}
    processed = set()

    for name, tensor in all_weights.items():
        if name in processed:
            continue

        if name.endswith(".qscale_weight"):
            # This scale pairs with the weight of the same prefix
            prefix = name[: -len(".qscale_weight")]
            weight_name = prefix + ".weight"
            if weight_name in all_weights:
                # Dequantize
                weight_fp8 = all_weights[weight_name]
                qscale = tensor
                # Infer block_size_in from shape
                # weight: [out, in], qscale: [out, num_blocks]
                # in = block_size_in * num_blocks, so block_size_in = in / num_blocks
                out_f, in_f = weight_fp8.shape
                num_blocks = qscale.shape[1]
                block_size_in = (in_f + num_blocks - 1) // num_blocks

                dq_weight = DequantizedLinear._dequantize(
                    None, weight_fp8, qscale, block_size_in
                )
                result[weight_name] = dq_weight.to(device=device, dtype=dtype)
                processed.add(name)
                processed.add(weight_name)
            else:
                # Standalone qscale (shouldn't happen, but keep)
                result[name] = tensor.to(device=device, dtype=dtype)
                processed.add(name)
        elif not any(name.endswith(suf) for suf in [".qscale_weight"]):
            # Regular tensor (not part of a quantized pair)
            if name + ".qscale_weight" not in all_weights:
                result[name] = tensor.to(device=device, dtype=dtype)
                processed.add(name)

    return result
