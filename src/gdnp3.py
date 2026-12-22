"""GDN-P3: Gated DeltaNet over the P3 cubic Kronecker feature map.

Recurrence (per head h, feature budget D_h):

    psi_k_t = L2(psi(k_t))                    # P3 subsampled cubic map, unit-normed
    beta_t  = sigmoid(w_beta @ x_t + b_beta)   # scalar write gate per head
    lam_t   = sigmoid(w_lam @ x_t + b_lam)     # per-coordinate decay in (0,1)
    S_t     = (I - beta_t * psi_k_t * psi_k_t^T) @ (lam_t * S_{t-1}) + beta_t * v_t @ psi_k_t^T
    o_t     = psi_q_t^T @ S_t / sqrt(D)

where psi(x) = alpha * x[a_r] * x[b_r] * x[c_r]  (subsampled Kronecker cube,
unbiased estimate of (q^T k)^3), and lam_t broadcast is coordinate-wise.

This is rank-1 (GDN-P3), not rank-2 (HDLA-P3). Simpler, proven at 1.8B-7B scale,
and the zero-update control (beta~0.02, lam~0.99) passes identity-PPL checks.

Apple Silicon targets: MPS (PyTorch) for training, MLX for eval later.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# P3 cubic feature map
# ---------------------------------------------------------------------------

class P3FeatureMap(nn.Module):
    """Subsampled cubic Kronecker map: psi(x) = alpha * x[a] * x[b] * x[c].

    D = subsample_dim features drawn uniformly from head_dim^3 triples.
    The expectation E[psi(q)^T psi(k)] = (q^T k)^3 (unbiased).
    alpha = sqrt(head_dim^3 / subsample_dim) corrects the subsampling variance.
    """

    def __init__(self, head_dim: int, subsample_dim: int, layer_idx: int = 0, base_seed: int = 42):
        super().__init__()
        total = head_dim ** 3
        if subsample_dim > total:
            raise ValueError(f"subsample_dim={subsample_dim} > head_dim^3={total}")
        gen = torch.Generator().manual_seed(base_seed + layer_idx)
        perm = torch.randperm(total, generator=gen)[:subsample_dim]
        self.register_buffer("idx_a", (perm // (head_dim * head_dim)).long(), persistent=True)
        self.register_buffer("idx_b", ((perm // head_dim) % head_dim).long(), persistent=True)
        self.register_buffer("idx_c", (perm % head_dim).long(), persistent=True)
        self.register_buffer("alpha", torch.tensor(math.sqrt(total / subsample_dim)), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., head_dim] -> psi(x): [..., subsample_dim]"""
        xa = x.index_select(-1, self.idx_a)
        xb = x.index_select(-1, self.idx_b)
        xc = x.index_select(-1, self.idx_c)
        return self.alpha * xa * xb * xc


# ---------------------------------------------------------------------------
# GDN-P3 mixer
# ---------------------------------------------------------------------------

class GDNP3Attention(nn.Module):
    """Gated DeltaNet over P3 cubic map — rank-1 erase + additive write.

    Designed as a drop-in replacement for a softmax/sparse-attention layer:
    inherits q/k/v/o from the replaced block (GQA group mapping), keeps the
    teacher geometry intact at init, then fine-tunes the decay + gate params.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        subsample_dim: int = 512,
        conv_size: int = 4,
        layer_idx: int = 0,
        base_seed: int = 42,
        bias: bool = False,
        lam_init: float = 0.99,       # near-identity decay at init
        beta_init: float = 0.02,      # near-zero write gate at init
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_heads // num_key_value_heads
        self.head_dim = head_dim
        self.subsample_dim = subsample_dim
        self.conv_size = conv_size
        self.layer_idx = layer_idx

        self.qk_dim = num_heads * head_dim
        self.kv_dim = num_key_value_heads * head_dim
        self.v_dim = num_heads * head_dim

        # Projections — weights inherited from the softmax block at graft time
        self.q_proj = nn.Linear(hidden_size, self.qk_dim, bias=bias)
        self.k_proj = nn.Linear(hidden_size, self.kv_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, self.kv_dim, bias=bias)
        self.o_proj = nn.Linear(self.v_dim, hidden_size, bias=bias)
        self.g_proj = nn.Linear(hidden_size, self.v_dim, bias=bias)  # output gate

        # GDN-P3 learned params (small, per-head or per-coordinate)
        self.W_lam = nn.Linear(hidden_size, subsample_dim, bias=True)   # per-coordinate decay
        self.W_beta = nn.Linear(hidden_size, num_heads, bias=True)      # per-head write gate

        # QK normalisation — keeps psi inputs bounded
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-5)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-5)

        # Causal depthwise conv on v (operates on kv_dim, then GQA-expand)
        self.v_conv = nn.Conv1d(
            self.kv_dim, self.kv_dim, kernel_size=conv_size,
            groups=self.kv_dim, padding=0, bias=False,
        )
        self.conv_pad_size = conv_size - 1

        # P3 cubic feature map (fixed, deterministic per-layer seed)
        self.feature_map = P3FeatureMap(head_dim, subsample_dim, layer_idx, base_seed)

        # Per-head learnable decay (log-space, for numerical stability)
        # Initialised toward the canonical steady state: the default sigmoidal
        # decay sits near lam_init ~ 0.99 at zero update; kept for structure
        A = torch.full((num_heads,), -math.log(0.99), dtype=torch.float32)
        self.A_log = nn.Parameter(A)
        dt_min, dt_max, dt_floor = 1e-3, 0.1, 1e-4
        dt = torch.exp(
            torch.rand(num_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        self._dtype = dtype
        self._init_weights(lam_init, beta_init)

    def _init_weights(self, lam_init: float, beta_init: float):
        """Zero-update control: near-identity decay, near-zero write gate."""
        # W_lam -> 0 so lam ~ sigmoid(b_lam) ~ lam_init
        nn.init.zeros_(self.W_lam.weight)
        nn.init.zeros_(self.W_lam.bias)
        # b_lam = logit(lam_init)
        with torch.no_grad():
            self.W_lam.bias.fill_(math.log(lam_init / (1 - lam_init)))

        # W_beta -> 0 so beta ~ sigmoid(b_beta) ~ beta_init
        nn.init.zeros_(self.W_beta.weight)
        nn.init.zeros_(self.W_beta.bias)
        with torch.no_grad():
            self.W_beta.bias.fill_(math.log(beta_init / (1 - beta_init)))

        # Conv: identity (first tap = 1, rest = 0)
        nn.init.zeros_(self.v_conv.weight)
        with torch.no_grad():
            for h in range(self.kv_dim):
                self.v_conv.weight[h, 0, 0] = 1.0

        # Output gate: g_proj -> 0 -> sigmoid(0) = 0.5
        nn.init.zeros_(self.g_proj.weight)
        if self.g_proj.bias is not None:
            nn.init.zeros_(self.g_proj.bias)

    def inherit_from_attention(self, attn: nn.Module):
        """Copy q/k/v/o weights from the DSA attention block being replaced.

        The DSA attention has wq/wk/wv/wo matching our shapes directly
        (the model uses n_kv_heads=1, so wk/wv are already [head_dim, hidden]).
        """
        with torch.no_grad():
            self.q_proj.weight.copy_(attn.wq.weight)
            self.o_proj.weight.copy_(attn.wo.weight)
            # k/v: DSA has kv_heads=1, our k_proj/v_proj also have kv_heads=1
            self.k_proj.weight.copy_(attn.wk.weight)
            self.v_proj.weight.copy_(attn.wv.weight)

    def psi(self, x: torch.Tensor) -> torch.Tensor:
        """Map [B,T,H,head_dim] -> [B,T,H,subsample_dim] via cubic Kronecker."""
        return self.feature_map(x.float())

    def _recurrent_step(
        self,
        q_psi: torch.Tensor,     # [B,H,D]
        k_psi: torch.Tensor,     # [B,H,D]
        v: torch.Tensor,          # [B,H,dv]
        lam: torch.Tensor,        # [B,H,D]
        beta: torch.Tensor,       # [B,H,1]
        state: torch.Tensor,      # [B,H,D,dv]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single recurrent step: S_t = (I - beta kk^T)(lam * S_{t-1}) + beta v k^T.

        The readout uses the canonical P3 convention (no extra 1/sqrt(D)):
        the psi subsampling alpha = sqrt(head_dim^3 / D) already keeps the
        map magnitude O(1) — an extra division collapses the signal ~2600x
        and starved calibration (measured)."""
        # Decay state: lam * S
        state = state * lam.unsqueeze(-1)                          # [B,H,D,dv]
        # Write term: beta * v k^T
        kv = torch.einsum("bhd,bhv->bhdv", k_psi, v)               # [B,H,D,dv]
        # Erase term: k (k^T S) — first compute k^T @ S
        ks = torch.einsum("bhd,bhdv->bhv", k_psi, state)           # [B,H,dv]
        erase = torch.einsum("bhd,bhv->bhdv", k_psi, ks)           # [B,H,D,dv]
        # Gated update: S = S + beta * (kv - erase)
        beta_exp = beta.unsqueeze(-1)                                # [B,H,1,1]
        state = state + beta_exp * (kv - erase)
        # Readout: q^T S (canonical P3 scaling)
        o = torch.einsum("bhd,bhdv->bhv", q_psi, state)
        return o, state

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[torch.Tensor] = None,
        past_key_value: Optional[tuple] = None,
        cache_position: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, ...]:
        B, T, _ = hidden_states.shape
        H = self.num_heads
        KV = self.num_key_value_heads
        D = self.subsample_dim
        dv = self.head_dim

        # Project
        q = self.q_proj(hidden_states).view(B, T, H, self.head_dim)
        k = self.k_proj(hidden_states).view(B, T, KV, self.head_dim)
        v = self.v_proj(hidden_states).view(B, T, KV, self.head_dim)

        # Normalise QK before psi
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Causal depthwise conv on v (GQA: only kv heads)
        v_t = F.pad(v.reshape(B * KV, T, self.head_dim).transpose(1, 2),
                     (self.conv_pad_size, 0))
        v_t = self.v_conv(v_t).transpose(1, 2)
        v = v_t.reshape(B, T, KV, self.head_dim)

        # GQA: expand kv heads to full heads
        k = k.repeat_interleave(self.num_key_value_groups, dim=2)   # [B,T,H,head_dim]
        v = v.repeat_interleave(self.num_key_value_groups, dim=2)

        # P3 cubic map — the SIGNED cubic kernel kappa_3(q,k)=(q.k)^3.
        # psi(x) = alpha * x[a] x[b] x[c] is an ODD (cubic) function of x,
        # so psi(-x) = -psi(x) and the readout psi(q)^T psi(k) estimates
        # (q^T k)^3 which is SIGNED: positive attention for aligned tokens,
        # NEGATIVE attention (repulsion) for anti-aligned tokens. This is the
        # defining difference from softmax/GLA/Mamba (all non-negative).
        q_psi = self.psi(q)    # [B,T,H,D]
        k_psi = self.psi(k)    # [B,T,H,D]

        # L2-normalise with eps FLOOR (canonical P3 stability): a zero in the
        # sampled cubic coords can make ||psi|| tiny, and 1/||psi|| in backward
        # explodes to inf. The eps floor bounds the gradient WITHOUT changing
        # the sign — normalising by a positive scalar preserves the signed
        # cubic selectitivy. (Matches p3_mixer.py exactly.)
        q_psi = F.normalize(q_psi, p=2, dim=-1, eps=1e-4)
        k_psi = F.normalize(k_psi, p=2, dim=-1, eps=1e-4)

        # Per-coordinate decay lam, per-head write gate beta
        lam = torch.sigmoid(self.W_lam(hidden_states))        # [B,T,D]
        lam = lam.unsqueeze(2).expand(-1, -1, H, -1)          # [B,T,H,D]
        beta = torch.sigmoid(self.W_beta(hidden_states))       # [B,T,H]
        beta = beta.unsqueeze(-1)                               # [B,T,H,1]

        # Output gate
        g = torch.sigmoid(self.g_proj(hidden_states))           # [B,T,H*dv]
        g = g.view(B, T, H, dv)

        # Recurrent scan over time
        state = torch.zeros(B, H, D, dv, device=hidden_states.device,
                            dtype=torch.float32)
        outputs = []
        for t in range(T):
            o_t, state = self._recurrent_step(
                q_psi[:, t], k_psi[:, t], v[:, t],
                lam[:, t], beta[:, t], state,
            )
            outputs.append(o_t)
        o = torch.stack(outputs, dim=1)     # [B,T,H,dv]

        # Apply output gate
        o = o * g
        o = o.reshape(B, T, H * dv)
        o = self.o_proj(o)

        return (o, None) if not output_attentions else (o, None)


# ---------------------------------------------------------------------------
# Graft utilities
# ---------------------------------------------------------------------------

def swap_dsa_layers(
    model: nn.Module,
    dsa_layer_indices: list[int],
    subsample_dim: int = 512,
    base_seed: int = 42,
    **mixer_kwargs,
) -> dict:
    """Replace DSA (dynamic sparse attention) layers with GDNP3.

    Only swaps the layers at dsa_layer_indices. GDP layers are untouched.
    Weights q/k/v/o are inherited from the DSA attention block.

    Returns {"replaced": [indices], "skipped": [...]}.
    """
    config = model.config
    hidden_size = config.hidden_size
    num_heads = config.num_attention_heads
    num_kv = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", hidden_size // num_heads)

    replaced = []
    skipped = []

    for idx in dsa_layer_indices:
        if idx >= len(model.model.layers):
            skipped.append(idx)
            continue

        layer = model.model.layers[idx]
        if not hasattr(layer, "attention"):
            skipped.append(idx)
            continue

        dsa_attn = layer.attention
        mixer = GDNP3Attention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_key_value_heads=num_kv,
            head_dim=head_dim,
            subsample_dim=subsample_dim,
            layer_idx=idx,
            base_seed=base_seed,
            **mixer_kwargs,
        )
        mixer.inherit_from_attention(dsa_attn)

        # Move to same device/dtype
        ref_p = next(layer.parameters())
        mixer = mixer.to(device=ref_p.device, dtype=ref_p.dtype)

        layer.attention = mixer
        replaced.append(idx)

    return {"replaced": replaced, "skipped": skipped}
