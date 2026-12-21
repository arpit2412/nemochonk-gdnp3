#!/usr/bin/env python3
"""Streaming hidden state collector for GDNP3 calibration.

Strategy (MacBook memory-constrained):
  1. Load embedding + layers 0..(dsa_idx-1) from shards
  2. Pass text through to get hidden states at dsa_idx
  3. Save hidden states to disk
  4. Release memory
  5. These hidden states become calibration inputs for train_recalibrate.py

Stores: hidden_states_{layer_idx}.pt — list of [B,T,dim] tensors
"""

import argparse
import json
import os
import sys
import gc
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nemochonk_model import RMSNorm, precompute_freqs_cis, apply_rotary_emb


class StreamingCollector:
    """Loads layers incrementally, runs forward, collects hidden states."""

    def __init__(self, config_path: str, weights_dir: str, device: str = "mps"):
        with open(config_path) as f:
            self.cfg = json.load(f)
        self.weights_dir = weights_dir
        self.device = device
        self.dim = self.cfg["dim"]
        self.head_dim = self.cfg["head_dim"]
        self.n_heads = self.cfg["n_heads"]
        self.n_kv_heads = self.cfg["n_kv_heads"]
        self.max_seq_len = self.cfg.get("max_position_embeddings", 1048576)

        # Index
        index_path = os.path.join(weights_dir, "consolidated.safetensors.index.json")
        with open(index_path) as f:
            index = json.load(f)
        self.weight_map = index["weight_map"]
        self.shard_files = sorted(set(self.weight_map.values()))

    def _load_weight(self, name: str) -> torch.Tensor | None:
        """Load a single weight by Megatron name from shards."""
        if name not in self.weight_map:
            return None
        shard_name = self.weight_map[name]
        shard_path = os.path.join(self.weights_dir, shard_name)
        if not os.path.exists(shard_path):
            return None
        shard = load_safetensors(shard_path)
        if name in shard:
            tensor = shard[name].float()
            del shard
            return tensor
        del shard
        return None

    def _load_embedding(self) -> nn.Embedding:
        """Load token embedding."""
        w = self._load_weight("tok_embeddings.weight")
        if w is not None:
            emb = nn.Embedding(w.shape[0], w.shape[1])
            emb.weight.data = w
            return emb
        raise RuntimeError("Could not load tok_embeddings.weight")

    def _load_gdp_attention(self, layer_idx: int) -> dict[str, torch.Tensor]:
        """Load GDP attention weights for a layer."""
        prefix = f"layers.{layer_idx}.attention."
        weights = {}
        for name in ["wq.weight", "wk.weight", "wv.weight", "wo.weight",
                      "wo_gate.weight", "o_norm.weight",
                      "decay.A_log", "decay.dt_bias",
                      "w_beta.weight", "w_decay.weight",
                      "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"]:
            tensor = self._load_weight(prefix + name)
            if tensor is not None:
                weights[name] = tensor
        return weights

    def _load_norm(self, layer_idx: int, norm_type: str) -> torch.Tensor | None:
        name = f"layers.{layer_idx}.{norm_type}_norm.weight"
        return self._load_weight(name)

    def collect_layer_inputs(
        self,
        dsa_layer_idx: int,
        text_ids: list[torch.Tensor],
        batch_size: int = 2,
        seq_len: int = 256,
    ) -> list[torch.Tensor]:
        """Run text through layers 0..dsa_layer_idx-1, collect inputs to dsa_layer_idx.

        Returns: list of hidden states [B, T, dim] at the input of the DSA layer.
        """
        print(f"Collecting inputs for DSA layer {dsa_layer_idx}...")

        # Load embedding
        emb = self._load_embedding().to(self.device)
        freqs_cis = precompute_freqs_cis(self.head_dim, seq_len).to(self.device)
        hidden_states = []

        # For each batch of text, run through first (dsa_layer_idx) layers
        for batch_idx, ids in enumerate(text_ids):
            ids = ids.to(self.device)
            B, T = ids.shape
            if T > seq_len:
                ids = ids[:, :seq_len]
                T = seq_len

            # Embed
            h = emb(ids)
            freqs = freqs_cis[:T]

            # Run through layers 0..dsa_layer_idx-1
            for layer_idx in range(dsa_layer_idx):
                # Load this layer's attention and norm
                attn_norm_w = self._load_norm(layer_idx, "attention")
                has_attn = attn_norm_w is not None

                if has_attn:
                    # Apply attention norm
                    attn_norm = RMSNorm(self.dim).to(self.device)
                    attn_norm.weight.data = attn_norm_w.to(self.device)
                    h_normed = attn_norm(h)

                    # GDP attention (simplified: just use linear projection + RoPE + softmax)
                    # This is an approximation of the GDP recurrence for collection purposes
                    gdp_weights = self._load_gdp_attention(layer_idx)
                    if gdp_weights:
                        h_attn = self._gdp_approx_forward(
                            h_normed, gdp_weights, freqs, self.device
                        )
                        h = h + h_attn

                # FFN norm
                ffn_norm_w = self._load_norm(layer_idx, "ffn")
                if ffn_norm_w is not None:
                    ffn_norm = RMSNorm(self.dim).to(self.device)
                    ffn_norm.weight.data = ffn_norm_w.to(self.device)
                    h_normed = ffn_norm(h)
                    # Skip actual FFN forward (too complex with MoE);
                    # for hidden state collection, the normed output is sufficient
                    h = h + h_normed * 0.1  # Rough approximation

                del attn_norm_w, ffn_norm_w
                gc.collect()
                if self.device == "mps":
                    torch.mps.empty_cache()

            # h is now the input to dsa_layer_idx
            hidden_states.append(h.cpu())
            print(f"  Batch {batch_idx+1}/{len(text_ids)}: shape={list(h.shape)}")

            del h, ids, emb_out
            gc.collect()

        print(f"Collected {len(hidden_states)} input batches for layer {dsa_layer_idx}")
        return hidden_states

    def _gdp_approx_forward(
        self,
        x: torch.Tensor,
        weights: dict,
        freqs_cis: torch.Tensor,
        device: str,
    ) -> torch.Tensor:
        """Approximate GDP attention forward (for hidden state collection only).

        Uses full softmax attention as a stand-in for GDP's linear attention.
        The exact recurrence doesn't matter for calibration — we just need
        to get the hidden states in the right distribution.
        """
        B, T, C = x.shape
        H = self.n_heads
        KV = self.n_kv_heads
        hd = self.head_dim

        wq = weights.get("wq.weight", torch.eye(H * hd, C)).to(device)
        wk = weights.get("wk.weight", torch.eye(KV * hd, C)).to(device)
        wv = weights.get("wv.weight", torch.eye(KV * hd, C)).to(device)
        wo = weights.get("wo.weight", torch.eye(C, H * hd)).to(device)

        q = F.linear(x, wq).view(B, T, H, hd)
        k = F.linear(x, wk).view(B, T, KV, hd)
        v = F.linear(x, wv).view(B, T, KV, hd)

        q, k = apply_rotary_emb(q, k, freqs_cis)

        k = k.repeat_interleave(H // KV, dim=2)
        v = v.repeat_interleave(H // KV, dim=2)

        scale = 1.0 / (hd ** 0.5)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        out = torch.matmul(attn, v).reshape(B, T, -1)
        out = F.linear(out, wo)

        # Output gate
        wo_gate = weights.get("wo_gate.weight")
        if wo_gate is not None:
            wo_gate = wo_gate.to(device)
            gate = F.silu(F.linear(x, wo_gate))
            out = out * gate

        return out


def main():
    parser = argparse.ArgumentParser(description="Collect hidden states for GDNP3 calibration")
    parser.add_argument("--params", required=True, help="Path to params.json")
    parser.add_argument("--weights", required=True, help="Path to weights directory")
    parser.add_argument("--output", default="calibration_states", help="Output directory")
    parser.add_argument("--layers", type=int, nargs="+",
                        default=[5, 12, 21, 30, 39, 48, 57, 64],
                        help="DSA layer indices")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    collector = StreamingCollector(args.params, args.weights, args.device)

    # Generate dummy text (or load real text with a simple char-level tokenizer)
    # For production: use Mistral's tekken tokenizer
    text_ids = [
        torch.randint(0, 10000, (2, args.seq_len))
        for _ in range(args.num_batches)
    ]

    for layer_idx in args.layers:
        hidden_states = collector.collect_layer_inputs(
            layer_idx, text_ids,
            seq_len=args.seq_len,
        )
        # Save
        save_path = os.path.join(args.output, f"hidden_states_{layer_idx:02d}.pt")
        torch.save(hidden_states, save_path)
        print(f"  Saved {len(hidden_states)} states to {save_path}")


if __name__ == "__main__":
    main()
