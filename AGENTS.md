# NemoChonk → GDNP3 Recalibration

Convert Mistral NemoChonk Nano 95B-A7B's DSA (dynamic sparse attention) layers to GDNP3 (Gated DeltaNet over P3 cubic feature map), then recalibrate on MacBook Apple Silicon to match original quality.

## Architecture

- **Base model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview`
- **72 layers** total: 29 GDP (untouched), 8 DSA → GDNP3, 4 FFN-only
- **GDNP3:** Rank-1 gated delta rule over P3 subsampled cubic Kronecker map
  - psi(x) = alpha * x[a] * x[b] * x[c] (unbiased estimate of (q^T k)^3)
  - S_t = (I - beta * kk^T)(lam * S_{t-1}) + beta * v k^T (rank-1)
  - O(L) time, O(D*dv) state per head
- **Training:** Layer-wise teacher-student distillation, MPS backend, MacBook
- **Eval:** RULER (4K→1M), MC STEM/non-STEM, Math, Code

## Project structure

```
src/
  gdnp3.py          # GDNP3 attention module (MPS compatible)
  model.py          # Full NemoChonk model with grafting
  mxfp4.py          # MXFP4 block dequantization
scripts/
  download_model.py # HF model downloader
  train_recalibrate.py  # Layer-wise recalibration training
  eval_benchmarks.py    # RULER + MC + Math + Code eval
  s3_manager.py     # S3 checkpoint lifecycle
  pipeline.sh       # End-to-end pipeline
```

## Quick start

```bash
# 1. Download model
python scripts/download_model.py

# 2. Run pipeline
P3_S3_BUCKET=my-bucket bash scripts/pipeline.sh

# 3. Eval on RunPod (long RULER)
# See eval_benchmarks.py output for RunPod commands
```

## Hard constraints

- **MacBook only** for training (MPS backend)
- **Only replace DSA layers** (not GDP) with GDNP3
- **All code Apple Silicon native** (no CUDA, no xformers)
- **Checkpoints:** best + last 3 per layer → S3
- **GitHub:** arpit2412/nemochonk-gdnp3
