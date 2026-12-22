#!/usr/bin/env python3
"""Run full GDNP3 calibration training with W&B logging."""
import wandb, os, sys, torch, gc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nemochonk_model import DSALayerWrapper, GDNP3LayerWrapper, calibrate_layer

MODEL_DIR = os.path.expanduser("~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview")

wandb.init(project="p3-nemochonk", entity="p3-state-ai", name="calib-auto")
PLAN = [(5,256,3000),(12,256,3000),(21,256,3000),(30,512,4000),(39,512,4000),(48,512,4000),(57,1024,5000),(64,1024,5000)]

for idx, ss_dim, steps in PLAN:
    print(f"Layer {idx} D={ss_dim} {steps} steps", flush=True)
    t = DSALayerWrapper(idx, {"dim":3072,"n_heads":16,"n_kv_heads":1,"head_dim":256}, MODEL_DIR)
    s = GDNP3LayerWrapper(t, subsample_dim=ss_dim, layer_idx=idx, beta_init=0.5, lam_init=0.9)
    m = calibrate_layer(t, s, [], steps=steps, lr=3e-3, device="mps", save_dir="checkpoints", logger=wandb)
    wandb.log({f"layer_{idx:02d}/done":1, f"layer_{idx:02d}/best_loss":m["best_loss"]})
    del t, s; gc.collect(); torch.mps.empty_cache()

wandb.finish()
