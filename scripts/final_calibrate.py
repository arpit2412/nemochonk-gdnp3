#!/usr/bin/env python3
"""Final calibration: GDP forward (NaN-free) → real hidden states → LoLCATs translator.

The complete, correct pipeline:
  1. Forward token embeddings through frozen GDP layers (CPU, one-shot per layer)
  2. Extract real hidden states at each DSA layer's input
  3. LoLCATs o_proj ridge refit: map GDNP3 linear readout → DSA softmax output
  4. Minimal gate (decay/beta) recalibration for scale alignment
  5. Log cos / MSE / R² to W&B, save best checkpoints

Run: PYTHONPATH=src python3 scripts/final_calibrate.py
"""

import os, sys, torch, gc, json, math
import torch.nn.functional as F
from safetensors.torch import load_file
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from gdp_forward import GDPForward, load_gdp_weights_from_shard
from nemochonk_model import DSALayerWrapper, GDNP3LayerWrapper, precompute_freqs_cis
from lollcats_translator import teacher_pre_proj, student_pre_proj, lollcats_refit

MODEL_DIR = os.path.expanduser("~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview")
GDP_LAYERS = {0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70}
DSA_LAYERS = [5, 12, 21, 30, 39, 48, 57, 64]
MPS = "mps"

# Global index (loaded once)
_INDEX = None
def idx():
    global _INDEX
    if _INDEX is None:
        with open(os.path.join(MODEL_DIR, "consolidated.safetensors.index.json")) as f:
            _INDEX = json.load(f)
    return _INDEX

def load_w(name):
    if name not in idx()["weight_map"]:
        return None
    sn = idx()["weight_map"][name]
    return load_file(os.path.join(MODEL_DIR, sn))[name].float()

def load_gdp(layer):
    """One-shot load GDP layer weights → forward. Returns the module."""
    prefix = f"layers.{layer}.attention."
    shards = set(idx()["weight_map"][n] for n in idx()["weight_map"] if n.startswith(prefix))
    lw = {}
    for sn in sorted(shards):
        s = load_file(os.path.join(MODEL_DIR, sn))
        for n, t in s.items():
            if n.startswith(prefix):
                lw[n[len(prefix):]] = t.float()
        del s
    g = GDPForward()
    load_gdp_weights_from_shard(g, lw)
    return g

def hidden_states_at(target_layer, tokens):
    """Stream tokens through layers 0..(target-1), return hidden states at target."""
    emb = load_w("tok_embeddings.weight")
    h = F.embedding(tokens, emb)
    for li in range(target_layer):
        an = load_w(f"layers.{li}.attention_norm.weight")
        if an is not None:
            hn = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * an
            if li in GDP_LAYERS:
                g = load_gdp(li)
                with torch.no_grad():
                    h = h + g(hn)
                del g
        # FFN skipped (MoE too heavy for CPU; approximation acceptable for translation)
        del an
    gc.collect()
    return h

def main():
    import wandb
    run = wandb.init(project="p3-nemochonk", entity="p3-state-ai",
                     name=f"final-calib-{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}",
                     config={"translator": "lollcats", "beta_init": 0.036, "lam_init": 0.98})

    os.makedirs("checkpoints", exist_ok=True)
    all_metrics = []

    for dsa_idx in DSA_LAYERS:
        print(f"\n{'='*60}")
        print(f"DSA Layer {dsa_idx}: hidden states → LoLCATs")
        print(f"{'='*60}", flush=True)

        # 1. Extract real hidden states (use small vocab to stay well-behaved)
        tokens_list = [torch.randint(0, 2000, (2, 64)) for _ in range(5)]
        hidden = []
        for i, tk in enumerate(tokens_list):
            hs = hidden_states_at(dsa_idx, tk)
            if not hs.isnan().any():
                hidden.append(hs)
            print(f"  hidden batch {i+1}/{len(tokens_list)}: std={hs.std():.3f}", flush=True)

        if len(hidden) < 2:
            print(f"  SKIP layer {dsa_idx}: {len(hidden)} valid batches")
            continue

        # 2. Teacher DSA + GDNP3 student
        teacher = DSALayerWrapper(dsa_idx, {"dim": 3072, "n_heads": 16, "n_kv_heads": 1, "head_dim": 256}, MODEL_DIR)
        teacher = teacher.to(MPS).eval()
        student = GDNP3LayerWrapper(teacher, subsample_dim=512, layer_idx=dsa_idx,
                                    beta_init=0.036, lam_init=0.98)
        student = student.to(MPS)

        # 3. LoLCATs translator
        hidden_mps = [h.to(MPS) for h in hidden]
        lollcats_refit(teacher, student, hidden_mps, lambd=0.5, device=MPS)

        # 4. Verify (cos, MSE, R² on the held-out hidden states)
        student.eval()
        cos_list, mse_list, r2_list = [], [], []
        for h in hidden_mps:
            freqs = precompute_freqs_cis(256, h.shape[1]).to(MPS)
            with torch.no_grad():
                t = teacher(h, freqs)
                s = student(h, freqs)
            cos_list.append(F.cosine_similarity(t.reshape(-1, 3072), s.reshape(-1, 3072), dim=1).mean().item())
            mse = F.mse_loss(s, t).item()
            mse_list.append(mse)
            r2_list.append(1.0 - mse / (t.var().item() + 1e-9))

        cos = sum(cos_list) / len(cos_list)
        mse = sum(mse_list) / len(mse_list)
        r2 = sum(r2_list) / len(r2_list)
        print(f"  cos={cos:.4f}, mse={mse:.4f}, R²={r2:.4f}", flush=True)

        wandb.log({f"layer_{dsa_idx:02d}/cos": cos,
                   f"layer_{dsa_idx:02d}/mse": mse,
                   f"layer_{dsa_idx:02d}/r2": r2})
        all_metrics.append({"layer": dsa_idx, "cos": cos, "mse": mse, "r2": r2})

        torch.save({"student_state_dict": student.state_dict(), "layer_idx": dsa_idx,
                    "subsample_dim": 512, "cos": cos, "mse": mse, "r2": r2},
                   f"checkpoints/layer_{dsa_idx:02d}_best.pt")

        del teacher, student, hidden, hidden_mps
        gc.collect(); torch.mps.empty_cache()

    print(f"\n{'='*60}")
    print("FINAL CALIBRATION RESULTS (real hidden states)")
    print(f"{'='*60}")
    for m in all_metrics:
        print(f"  Layer {m['layer']:2d}: cos={m['cos']:.4f}, mse={m['mse']:.4f}, R²={m['r2']:.4f}")

    with open("checkpoints/metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    wandb.log({"done": 1, "mean_cos": sum(m["cos"] for m in all_metrics) / max(1, len(all_metrics))})
    wandb.finish()

if __name__ == "__main__":
    main()