#!/usr/bin/env python3
"""Diagnose output scale mismatch for teacher vs student."""
import os, sys, math
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nemochonk_model import DSALayerWrapper, GDNP3LayerWrapper, precompute_freqs_cis
from gdnp3 import GDNP3Attention

MODEL_DIR = os.path.expanduser("~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview")

torch.manual_seed(0)
teacher = DSALayerWrapper(5, dict(dim=3072, n_heads=16, n_kv_heads=1, head_dim=256), MODEL_DIR)
student = GDNP3LayerWrapper(teacher, subsample_dim=256, layer_idx=5)

teacher.eval(); student.eval()
x = torch.randn(2, 64, 3072)
freqs = precompute_freqs_cis(256, 64)

with torch.no_grad():
    # Teacher internals
    h = teacher.attention_norm(x)
    B, T, C = h.shape
    q = teacher.wq(h).view(B, T, 16, 256)
    k = teacher.wk(h).view(B, T, 1, 256)
    v = teacher.wv(h).view(B, T, 1, 256)
    from nemochonk_model import apply_rotary_emb
    q, k = apply_rotary_emb(q, k, freqs)
    k = k.repeat_interleave(16, dim=2)
    v = v.repeat_interleave(16, dim=2)
    attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(256), dim=-1)
    teacher_ctx = torch.matmul(attn, v)          # before wo
    teacher_out = teacher.wo(teacher_ctx.reshape(B, T, -1))
    print(f"teacher ctx (post-attn, pre-wo): std={teacher_ctx.std():.4f} mean={teacher_ctx.mean():.4f}")
    print(f"teacher out (post-wo):            std={teacher_out.std():.4f}")

    # Student internals
    mixed = student.attention
    qs = mixed.q_proj(h).view(B, T, 16, 256)
    ks = mixed.k_proj(h).view(B, T, 1, 256)
    vs = mixed.v_proj(h).view(B, T, 1, 256)
    qs = mixed.q_norm(qs)
    ks = mixed.k_norm(ks)
    qs = F.normalize(mixed.psi(qs), p=2, dim=-1)
    ks = F.normalize(mixed.psi(ks), p=2, dim=-1)
    lam = torch.sigmoid(mixed.W_lam(h)).reshape(B, T, 1, 256)
    beta = torch.sigmoid(mixed.W_beta(h)).reshape(B, T, 16, 1)
    v_exp = vs.repeat_interleave(16, dim=2)
    k_exp = ks.repeat_interleave(16, dim=2)
    # run recurrence manually
    state = torch.zeros(B, 16, 256, 256)
    out = []
    for t in range(T):
        state = state * lam[:, t].unsqueeze(-1)
        kt = k_exp[:, t]
        vt = v_exp[:, t]
        ks_t = torch.einsum("bhd,bhdv->bhv", kt, state)
        erase = torch.einsum("bhd,bhv->bhdv", kt, ks_t)
        write = torch.einsum("bhd,bhv->bhdv", kt, vt)
        state = state + beta[:, t].unsqueeze(-1) * (write - erase)
        qt = qs[:, t]
        o = torch.einsum("bhd,bhdv->bhv", qt, state)  # canonical P3 readout
        out.append(o)
    readout = torch.stack(out, dim=1)
    g = torch.sigmoid(mixed.g_proj(h)).view(B, T, 16, 256)
    gated = readout * g
    so = mixed.o_proj(gated.reshape(B, T, -1))
    print(f"student readout (pre-gate):       std={readout.std():.6f}")
    print(f"student gated (post-gate):        std={gated.std():.6f}")
    print(f"student out (post-o_proj):        std={so.std():.6f}")
    print(f"gate value mean:                  {g.mean():.4f}")
    print(f"beta mean:                        {beta.mean():.4f}")
    print(f"lam mean:                         {lam.mean():.4f}")
    print(f"readout/teacher-ctx ratio:        {readout.std()/teacher_ctx.std():.6f}")
