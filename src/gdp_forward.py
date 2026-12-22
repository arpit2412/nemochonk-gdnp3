"""GDP (Gated DeltaProduct) forward pass — the frozen layers we DON'T graft.

Architecture reverse-engineered from weights (NemoChonk layer 0):
  n_qk_heads=24, qk_head_dim=128, n_v_heads=24, v_head_dim=64
  num_householder=3, conv_size=4, output_gate=mamba2

Weight shapes (confirmed):
  wq          [3072, 3072]   q projection (24×128)
  wk          [9216, 3072]   k projection (3×24×128 = 72×128)  
  wv          [4608, 3072]   v projection (3×24×64  = 72×64)
  wo          [3072, 1536]   output projection (24×64 → 3072)
  wo_gate     [1536, 3072]   Mamba2-style output gate
  w_beta      [72, 3072]     per-head per-Householder β (24×3=72)
  w_decay     [24, 3072]     per-head decay modulation
  decay.A_log [24]           per-head log-decay base
  decay.dt_bias [24]         per-head dt bias
  q_conv1d    [3072, 4]      depthwise causal conv on q
  k_conv1d    [9216, 4]      depthwise causal conv on k
  v_conv1d    [4608, 4]      depthwise causal conv on v
  o_norm      [1536]         RMSNorm on attention output

Recurrence (DeltaProduct, arXiv 2502.10297, adapted for GDN):
  Per token t:
    q_t = wq(x_t)       [B, 24, 128]
    k_t = wk(x_t)        [B, 72, 128]  — 3 Householder × 24 heads
    v_t = wv(x_t)        [B, 72, 64]   — 3 Householder × 24 heads
    beta_t = σ(w_beta(x_t))    [B, 72] in (0,1)
    decay_t = softplus(A_log + softplus(w_decay(x_t)) * dt_bias)  [B, 24]

    Apply causal depthwise conv to q,k,v.

    For each head h (24 heads):
      S_h = γ_h * S_h    [decay, scalar per head]
      For i in 0,1,2 (3 householders):
        ki = k_t[h*3+i]  [128]
        vi = v_t[h*3+i]  [64]
        βi = beta_t[h*3+i]
        S_h = (I - βi ki ki^T) S_h + ki vi^T   [128×64]
      o_h = q_t[h]^T S_h  [64]

    y = gate(x_t) * wo(o_norm(o))   [3072]

This ONLY does a single forward pass for hidden-state extraction.
Not optimised — the sequential scan is slow but memory-efficient.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GDPForward(nn.Module):
    """Minimal GDP (Gated DeltaProduct) forward — loads weights, runs 3-Householder recurrence."""

    def __init__(self, hidden_size: int = 3072, n_qk_heads: int = 24,
                 qk_head_dim: int = 128, n_v_heads: int = 24,
                 v_head_dim: int = 64, num_hh: int = 3, conv_size: int = 4):
        super().__init__()
        self.hidden = hidden_size
        self.n_qk_heads = n_qk_heads
        self.qk_dim = qk_head_dim
        self.n_v_heads = n_v_heads
        self.v_dim = v_head_dim
        self.num_hh = num_hh
        self.conv_size = conv_size

        qk = n_qk_heads * qk_head_dim          # 3072
        vd = n_v_heads * v_head_dim            # 1536
        kd = num_hh * qk                        # 9216
        vd_hh = num_hh * vd                     # 4608
        beta_count = num_hh * n_qk_heads       # 72

        self.wq = nn.Linear(hidden_size, qk, bias=False)
        self.wk = nn.Linear(hidden_size, kd, bias=False)
        self.wv = nn.Linear(hidden_size, vd_hh, bias=False)
        self.wo = nn.Linear(vd, hidden_size, bias=False)
        self.wo_gate = nn.Linear(hidden_size, vd, bias=False)   # gate from input
        self.w_beta = nn.Linear(hidden_size, beta_count, bias=True)
        self.w_decay = nn.Linear(hidden_size, n_qk_heads, bias=True)
        self.o_norm = nn.RMSNorm(vd)

        # Per-head decay parameters (not projectors, raw params)
        self.A_log = nn.Parameter(torch.zeros(n_qk_heads))
        self.dt_bias = nn.Parameter(torch.zeros(n_qk_heads))

        # Depthwise causal convs
        self.q_conv = nn.Conv1d(qk, qk, conv_size, groups=qk, bias=False)
        self.k_conv = nn.Conv1d(kd, kd, conv_size, groups=kd, bias=False)
        self.v_conv = nn.Conv1d(vd_hh, vd_hh, conv_size, groups=vd_hh, bias=False)

    def _conv1d(self, conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        """Apply causal depthwise conv: pad left, conv, return valid portion."""
        B, T, C = x.shape
        x_t = F.pad(x.transpose(1, 2), (self.conv_size - 1, 0))
        return conv(x_t).transpose(1, 2)   # [B, T, C]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, hidden] → output: [B, T, hidden]"""
        B, T, _ = x.shape
        H = self.n_qk_heads     # 24
        D = self.qk_dim          # 128
        dv = self.v_dim          # 64
        nh = self.num_hh         # 3

        # Project
        q = self.wq(x)           # [B, T, 3072]
        k = self.wk(x)           # [B, T, 9216]
        v = self.wv(x)           # [B, T, 4608]

        # Causal depthwise convs
        q = self._conv1d(self.q_conv, q)
        k = self._conv1d(self.k_conv, k)
        v = self._conv1d(self.v_conv, v)

        # Reshape
        q = q.reshape(B, T, H, D)                             # [B,T,24,128]
        k = k.reshape(B, T, nh, H, D)                         # [B,T,3,24,128]
        v = v.reshape(B, T, nh, H, dv)                        # [B,T,3,24,64]

        # L2-normalise keys (eps floor) — standard in DeltaNet/GDP to bound
        # the |k k^T| erase magnitude and prevent state explosion on outlier
        # embeddings (the NaN source observed for high-vocab tokens at T>=32).
        k = F.normalize(k, p=2, dim=-1, eps=1e-4)

        # Decay: per-head, scalar
        g_decay = F.softplus(self.w_decay(x))                 # [B,T,24]
        decay = self.A_log.float() + g_decay * self.dt_bias.float()
        decay = F.softplus(decay)                              # [B,T,24] positive
        gamma = torch.exp(-decay)                               # [B,T,24] in (0,1)

        # Beta: per-head per-Householder
        beta = torch.sigmoid(self.w_beta(x))                   # [B,T,72]
        beta = beta.reshape(B, T, nh, H)                       # [B,T,3,24]

        # ——— Sequential recurrence ———
        state = torch.zeros(B, H, D, dv, device=x.device,
                            dtype=torch.float32)               # [B,24,128,64]
        outs = []
        for t in range(T):
            # Decay state
            state = state * gamma[:, t, :, None, None]        # [B,24,1,1]

            # 3 Householder steps
            for i in range(nh):
                ki = k[:, t, i]                                 # [B,24,128]
                vi = v[:, t, i]                                 # [B,24,64]
                bi = beta[:, t, i]                              # [B,24]

                # Erase along ki
                ks = torch.einsum("bhd,bhdv->bhv", ki, state)  # [B,24,64]
                erase = torch.einsum("bhd,bhv->bhdv", ki, ks)   # [B,24,128,64]
                # Write vi along ki
                write = torch.einsum("bhd,bhv->bhdv", ki, vi)   # [B,24,128,64]

                # Gated update: S = S - β·erase + write
                state = state + bi[:, :, None, None] * (write - erase)

            # Readout
            o = torch.einsum("bhd,bhdv->bhv", q[:, t], state)  # [B,24,64]
            outs.append(o)

        o = torch.stack(outs, dim=1)                            # [B,T,24,64]
        o = o.reshape(B, T, H * dv)                             # [B,T,1536]

        # Mamba2-style output gate: gate from INPUT, applied to attention output
        o_norm = self.o_norm(o)                            # [B,T,1536]
        gate = F.silu(self.wo_gate(x))                      # [B,T,1536] gate from input
        out = self.wo(o_norm * gate)                         # [B,T,3072]
        return out


def load_gdp_weights_from_shard(layer: GDPForward, weights: dict[str, torch.Tensor]):
    """Load GDP weights from shard dict. Keys already have prefix stripped (like 'wq.weight')."""
    layer.wq.weight.data = weights["wq.weight"].float()
    layer.wk.weight.data = weights["wk.weight"].float()
    layer.wv.weight.data = weights["wv.weight"].float()
    layer.wo.weight.data = weights["wo.weight"].float()
    layer.wo_gate.weight.data = weights["wo_gate.weight"].float()
    layer.w_beta.weight.data = weights["w_beta.weight"].float()
    layer.w_decay.weight.data = weights["w_decay.weight"].float()
    layer.A_log.data = weights["decay.A_log"].float()
    layer.dt_bias.data = weights["decay.dt_bias"].float()
    layer.o_norm.weight.data = weights["o_norm.weight"].float()

    for name in ["q_conv1d", "k_conv1d", "v_conv1d"]:
        key = f"{name}.weight"
        if key in weights:
            w = weights[key].float()
            if w.dim() == 2:
                w = w.unsqueeze(1)
            conv = getattr(layer, {"q_conv1d": "q_conv", "k_conv1d": "k_conv", "v_conv1d": "v_conv"}[name])
            conv.weight.data = w


def test_gdp_layer(layer_idx: int = 0):
    """Quick test: load a real GDP layer and check forward pass."""
    import os, json
    from safetensors.torch import load_file

    MODEL_DIR = os.path.expanduser("~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview")
    with open(os.path.join(MODEL_DIR, "consolidated.safetensors.index.json")) as f:
        index = json.load(f)

    # Find which shard has layer weights
    prefix = f"layers.{layer_idx}.attention."
    weight_map = index["weight_map"]
    shard_files = set()
    for name in weight_map:
        if name.startswith(prefix):
            shard_files.add(weight_map[name])

    gdp = GDPForward()
    # Load from all relevant shards
    for shard_name in sorted(shard_files):
        shard = load_file(os.path.join(MODEL_DIR, shard_name))
        layer_weights = {k[len(prefix):]: v for k, v in shard.items() if k.startswith(prefix)}
        try:
            load_gdp_weights_from_shard(gdp, layer_weights)
            break       # loaded from first shard, weights are complete
        except KeyError:
            pass
        del shard

    gdp.eval()
    x = torch.randn(2, 32, 3072)   # batch=2, 32 tokens
    with torch.no_grad():
        out = gdp(x)
    print(f"  GDP layer {layer_idx}: in {list(x.shape)} → out {list(out.shape)}")
    print(f"    mean={out.mean():.4f}, std={out.std():.4f}  (expected: near-zero mean, O(1) std)")
    assert out.shape == (2, 32, 3072), f"Bad shape {out.shape}"
    print("  PASS")


if __name__ == "__main__":
    test_gdp_layer(0)
    test_gdp_layer(2)
    test_gdp_layer(4)
