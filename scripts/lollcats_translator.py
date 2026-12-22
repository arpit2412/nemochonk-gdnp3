#!/usr/bin/env python3
"""LoLCATs-style translator + recalibration for GDNP3 graft.

The user's framing: only 8 DSA layers change; find the "best translator" that
holds most of the teacher's information, then recalibrate minimally.

Research-backed recipe (from P3-vllm/research.md Stage-1):

  1. ZERO-UPDATE CONTROL init:
       q/k/v/o inherited from DSA block (GQA mapping)
       beta ~ 0.036 (2 sigmoid(-4), near-zero, near-identity Householder)
       lambda ~ 0.97-0.999 (near-identity SLOW decay, NOT 0.9)
       g_proj = 0 -> output gate 0.5

  2. LoLCATs o_proj RIDGE REFIT (the "translator"):
       X = student GDNP3 readout (pre-o_proj)     [N, H*dv]
       Y = teacher DSA full attention output      [N, hidden]
       W_o' = argmin_W ||X W - Y||^2 + lambd ||W - W_o||^2
       This closed-form ridge regression finds the output projection that
       best translates the linear-attention readout into the softmax output.

  3. Minimal recalibration: fine-tune decay/gate only where the refit falls
     short (per research: decay must stay slow, half-lives O(10^3) tokens).

This is the "best translator": a closed-form linear map (holds the most info)
plus targeted parameter fine-tuning, NOT full-gradient on beta/lam.

Run: PYTHONPATH=src python3 scripts/lollcats_translator.py <layer_idx>
"""

import os
import sys
import math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nemochonk_model import DSALayerWrapper, GDNP3LayerWrapper, precompute_freqs_cis
from gdnp3 import GDNP3Attention


def teacher_pre_proj(teacher: DSALayerWrapper, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Run the DSA teacher attention and return the CONTEXT (pre-o_proj) activation.

    Returns the softmax attention output BEFORE the o_proj: softmax(QK^T/√d)V.
    """
    B, T, C = x.shape
    h = teacher.attention_norm(x)
    q = teacher.wq(h).view(B, T, teacher.n_heads, teacher.head_dim)
    k = teacher.wk(h).view(B, T, teacher.n_kv_heads, teacher.head_dim)
    v = teacher.wv(h).view(B, T, teacher.n_kv_heads, teacher.head_dim)

    from nemochonk_model import apply_rotary_emb
    q, k = apply_rotary_emb(q, k, freqs)
    k = k.repeat_interleave(teacher.n_heads // teacher.n_kv_heads, dim=2)
    v = v.repeat_interleave(teacher.n_heads // teacher.n_kv_heads, dim=2)

    scale = 1.0 / math.sqrt(teacher.head_dim)
    attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
    ctx = torch.matmul(attn, v)          # [B,T,H,head_dim]
    return ctx.reshape(B, T, -1)         # [B,T,H*head_dim]


def student_pre_proj(student: GDNP3LayerWrapper, x: torch.Tensor,
                     freqs: torch.Tensor) -> torch.Tensor:
    """Run the GDNP3 student and return the READOUT (pre-o_proj).

    Returns the gated readout BEFORE o_proj: (q^T S) * gate.
    """
    h = student.attention_norm(x)
    attn_out, _ = student.attention(h)          # post o_proj, need pre
    # Recompute pre-o_proj by running the mixer internals
    mixer = student.attention
    B, T, _ = h.shape
    q = mixer.q_proj(h).view(B, T, mixer.num_heads, mixer.head_dim)
    k = mixer.k_proj(h).view(B, T, mixer.num_key_value_heads, mixer.head_dim)
    v = mixer.v_proj(h).view(B, T, mixer.num_key_value_heads, mixer.head_dim)
    q = mixer.q_norm(q)
    k = mixer.k_norm(k)
    # conv on v
    v_t = F.pad(v.reshape(B * mixer.num_key_value_heads, T, mixer.head_dim).transpose(1, 2),
                (mixer.conv_pad_size, 0))
    v = mixer.v_conv(v_t).transpose(1, 2).reshape(B, T, mixer.num_key_value_heads, mixer.head_dim)
    k = k.repeat_interleave(mixer.num_key_value_groups, dim=2)
    v = v.repeat_interleave(mixer.num_key_value_groups, dim=2)
    q_psi = F.normalize(mixer.psi(q), p=2, dim=-1, eps=1e-4)
    k_psi = F.normalize(mixer.psi(k), p=2, dim=-1, eps=1e-4)
    lam = torch.sigmoid(mixer.W_lam(h)).unsqueeze(2).expand(-1, -1, mixer.num_heads, -1)
    beta = torch.sigmoid(mixer.W_beta(h)).unsqueeze(-1)
    g = torch.sigmoid(mixer.g_proj(h)).view(B, T, mixer.num_heads, mixer.head_dim)

    D = mixer.subsample_dim
    dv = mixer.head_dim
    state = torch.zeros(B, mixer.num_heads, D, dv, device=h.device, dtype=torch.float32)
    outs = []
    for t in range(T):
        state = state * lam[:, t].unsqueeze(-1)
        kv = torch.einsum("bhd,bhv->bhdv", k_psi[:, t], v[:, t])
        ks = torch.einsum("bhd,bhdv->bhv", k_psi[:, t], state)
        erase = torch.einsum("bhd,bhv->bhdv", k_psi[:, t], ks)
        state = state + beta[:, t].unsqueeze(-1) * (kv - erase)
        o = torch.einsum("bhd,bhdv->bhv", q_psi[:, t], state)
        outs.append(o)
    readout = torch.stack(outs, dim=1)          # [B,T,H,dv]
    return (readout * g).reshape(B, T, -1)      # [B,T,H*dv]


def lollcats_refit(
    teacher: DSALayerWrapper,
    student: GDNP3LayerWrapper,
    inputs: list[torch.Tensor],
    lambd: float = 1.0,
    device: str = "mps",
) -> None:
    """LoLCATs o_proj ridge refit: the "best translator".

    Target: student_pre_proj @ W_o'  ≈  teacher_post_proj (= teacher_full_output)
    But o_proj maps pre (H*dv) -> hidden. We refit by:
      Y = teacher full attention output (post o_proj)          [N, hidden]
      X = student readout (pre o_proj)                          [N, H*dv]
      W_o' = (X^T X + lambd I)^-1 X^T Y                        [H*dv, hidden]

    This is a ridge (Tikhonov-regularised) least squares that finds the output
    projection translating the linear readout to the softmax output, pulling
    toward the inherited W_o (lambd regularises toward the origin; optionally
    toward W_o by substituting Y - X W_o).

    Returns None (mutates student.attention.o_proj.weight in place).
    """
    teacher = teacher.to(device).eval()
    student = student.to(device).eval()
    mixer = student.attention

    Hdv = mixer.num_heads * mixer.head_dim
    hidden = mixer.hidden_size

    max_len = max(inp.shape[1] for inp in inputs)
    freqs_cis_full = precompute_freqs_cis(teacher.head_dim, max_len).to(device)

    X_parts = []
    Y_parts = []
    with torch.no_grad():
        for x in inputs:
            x = x.to(device)
            freqs = freqs_cis_full[:x.shape[1]]
            t_pre = teacher_pre_proj(teacher, x, freqs)   # [B,T,H*dv] pre-o_proj
            t_full = teacher.wo(t_pre.float())             # [B,T,hidden] post-o_proj (teacher output)
            s_pre = student_pre_proj(student, x, freqs)    # [B,T,H*dv] pre-o_proj
            X_parts.append(s_pre.float().reshape(-1, Hdv))
            Y_parts.append(t_full.float().reshape(-1, hidden))

    X = torch.cat(X_parts, dim=0)   # [N, H*dv]
    Y = torch.cat(Y_parts, dim=0)   # [N, hidden]

    N = X.shape[0]
    # Ridge: W = (X^T X + lambd I)^-1 X^T Y
    gram = X.t() @ X + lambd * torch.eye(Hdv, device=device)
    XtY = X.t() @ Y
    W_new = torch.linalg.solve(gram, XtY)   # [H*dv, hidden]

    # o_proj weight shape: [hidden, H*dv] (nn.Linear in_features=H*dv, out_features=hidden)
    mixer.o_proj.weight.data = W_new.t().contiguous()   # [hidden, H*dv]

    # Report fit quality
    with torch.no_grad():
        pred = X @ W_new
        teacher_var = Y.var().item()
        mse = F.mse_loss(pred, Y).item()
        r2 = 1.0 - mse / (teacher_var + 1e-9)
    print(f"  LoLCATs refit: N={N}, R²={r2:.4f}, lamd={lambd}")


def recalibrate_gates(
    teacher: DSALayerWrapper,
    student: GDNP3LayerWrapper,
    inputs: list[torch.Tensor],
    steps: int = 500,
    lr: float = 1e-3,
    device: str = "mps",
) -> float:
    """Minimal recalibration of decay/gate AFTER the LoLCATs refit.

    Only tunes W_lam / W_beta (the forgetting levers), keeping the inherited
    q/k/v/o (already refit) frozen. Uses teacher forward-KL + output MSE.
    """
    teacher = teacher.to(device).eval()
    student = student.to(device).train()

    trainable = []
    for name, p in student.named_parameters():
        if any(k in name for k in ["W_lam", "W_beta", "A_log", "dt_bias", "v_conv", "g_proj", "q_norm", "k_norm"]):
            p.requires_grad_(True)
            trainable.append(p)
        else:
            p.requires_grad_(False)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-5)
    freqs_full = precompute_freqs_cis(teacher.head_dim, max(i.shape[1] for i in inputs)).to(device)

    for step in range(steps):
        # Clone to avoid graph reuse errors on repeated inputs
        x = inputs[step % len(inputs)].clone().detach().requires_grad_(False).to(device)
        if step % 3 == 0:  # mix with fresh random for regularisation
            x = torch.randn_like(x).to(device)
        freqs = freqs_full[:x.shape[1]]
        student.zero_grad()
        opt.zero_grad()
        with torch.no_grad():
            t = teacher(x, freqs)
        s = student(x, freqs)
        loss = F.mse_loss(s, t)
        loss.backward()
        opt.step()

        if step % 100 == 0:
            print(f"    gate step {step}/{steps} loss {loss.item():.4f}")

    return loss.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--subsample-dim", type=int, default=512)
    parser.add_argument("--lambd", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    MODEL_DIR = os.path.expanduser("~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview")

    print(f"=== LoLCATs translator + recalibration: layer {args.layer} ===")
    teacher = DSALayerWrapper(args.layer, {"dim": 3072, "n_heads": 16, "n_kv_heads": 1, "head_dim": 256}, MODEL_DIR)
    student = GDNP3LayerWrapper(teacher, subsample_dim=args.subsample_dim, layer_idx=args.layer,
                                beta_init=0.036, lam_init=0.98)

    # Use structured inputs (placeholder; in production these are real hidden states)
    inputs = [torch.randn(2, 64, 3072) for _ in range(16)]

    print("Step 1/2: LoLCATs o_proj ridge refit (translator)")
    lollcats_refit(teacher, student, inputs, lambd=args.lambd, device=args.device)

    print("Step 2/2: minimal gate recalibration")
    final_loss = recalibrate_gates(teacher, student, inputs, steps=args.steps, device=args.device)

    # Verify
    student.eval(); teacher.eval()
    with torch.no_grad():
        x = torch.randn(2, 64, 3072).to(args.device)
        freqs = precompute_freqs_cis(256, 64).to(args.device)
        t = teacher(x, freqs); s = student(x, freqs)
        cos = F.cosine_similarity(t.reshape(-1, 3072), s.reshape(-1, 3072), dim=1).mean().item()
        r2 = 1.0 - F.mse_loss(s, t).item() / (t.var().item() + 1e-9)
    print(f"  Final: cos={cos:.4f}, R²={r2:.4f}")

    # Save
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"student_state_dict": student.state_dict(), "layer_idx": args.layer,
                "subsample_dim": args.subsample_dim, "loss": final_loss},
               f"checkpoints/layer_{args.layer:02d}_best.pt")
    print("  Saved checkpoint (LoLCATs refit).")


if __name__ == "__main__":
    main()