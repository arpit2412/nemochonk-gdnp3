# NemoChonk → GDNP3 Graft

Convert Mistral **NemoChonk Nano 95B-A7B**'s Dynamic Sparse Attention (DSA) layers to **GDNP3** (Gated DeltaNet over the P3 cubic Kronecker map), then recalibrate on Apple Silicon to match original quality.

## Architecture

| Component | Detail |
|---|---|
| Base model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total, 6.7B active) |
| Replaced | 8 DSA sparse attention layers: 5, 12, 21, 30, 39, 48, 57, 64 |
| Untouched | 29 GDP (Gated Delta Product) layers, MoE experts, FFN, embeddings |
| GDNP3 | Rank-1 gated delta rule over subsampled cubic Kronecker map |
| Hardware | MacBook Apple Silicon, MPS for training, Metal for inference |

## GDNP3 math

Per head (feature budget D):

```
psi(x) = alpha * x[a] * x[b] * x[c]     # unbiased estimate of (qᵀk)³
S_t     = (I - beta_t·k·kᵀ)(lam_t ⊙ S_{t-1}) + beta_t·v·kᵀ
o_t     = qᵀS_t / √D
```

O(L) time, O(D·dv) state per head. Zero-update init: beta→0.02, lam→0.99.

## Project layout

```
src/
  gdnp3.py              PyTorch GDNP3 module (MPS native)
  nemochonk_model.py    DSA teacher loader + GDNP3 student + calibrator
  mlx_gdnp3.py          MLX Metal-kernel GDNP3 for inference
  model.py              Full model wrapper (dev)
  loader.py, mxfp4.py   Sharded weight loading
scripts/
  download_model.py     HF model download
  continuous_train.py   Autonomous multi-round training loop
  export_mlx.py         PyTorch → MLX checkpoints export
  export_model.py       Combined model exporter
  s3_manager.py         S3 checkpoint lifecycle
  eval_benchmarks.py    RULER / MC / Math / Code eval
  pipeline.sh           End-to-end pipeline
```

## Results (as of latest round)

| Layer | Best MSE | Status |
|---|---|---|
| 5 | 0.404 | converged |
| 12 | 0.375 | converged |
| 21 | 0.322 | converged |
| 30 | 0.517 | converged |
| 39 | 0.574 | converged |
| 48 | 0.800 | improving |
| 57 | 2.152 → retraining D=1024 | improving |
| 64 | 5.311 → retraining D=1024 | improving |

## Commands

```bash
# 1. Download model (~42GB, 4 shards)
python scripts/download_model.py

# 2. Recalibrate all 8 DSA layers (MPS)
PYTHONPATH=src python scripts/continuous_train.py \
    --params ~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview/params.json \
    --weights ~/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview \
    --output checkpoints

# 3. Export for MLX inference
python scripts/export_mlx.py

# 4. Sync to S3 (requires AWS creds via p3-research-sso or export P3_S3_BUCKET)
python scripts/s3_manager.py sync --bucket p3state-runpod-storage

# 5. Eval
python scripts/eval_benchmarks.py --model checkpoints --benchmarks mc,math,code
```

## Checkpoint policy

Keep **best + last 3** per layer. Sync to S3: `s3://p3state-runpod-storage/nemochonk-gdnp3/checkpoints/`. The S3 manager prunes old versions automatically.
