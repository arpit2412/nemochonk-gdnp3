#!/bin/bash
# Master pipeline: download → graft → train → eval → S3 sync
# Hard constraint: everything runs on MacBook (MPS backend)
# Long-length RULER eval (>32K) is deferred to RunPod but configured here.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# ── Config ──────────────────────────────────────────────────
HF_REPO="${HF_REPO:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MODEL_CACHE="${MODEL_CACHE:-$HOME/Library/Caches/nemochonk-gdnp3/models/NemoChonk-Nano-95B-A7B-Preview}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$PROJECT_DIR/checkpoints}"
DATA_DIR="${DATA_DIR:-$PROJECT_DIR/data}"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/results}"
S3_BUCKET="${P3_S3_BUCKET:-}"
S3_PREFIX="${S3_PREFIX:-nemochonk-gdnp3}"

STEPS="${STEPS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SEQ_LEN="${SEQ_LEN:-2048}"
SUBSAMPLE_DIM="${SUBSAMPLE_DIM:-512}"

DSA_LAYERS="5 12 21 30 39 48 57 64"

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  NemoChonk → GDNP3 Recalibration Pipeline (MacBook/MPS) ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Config:"
echo "  Model:     $HF_REPO"
echo "  Cache:     $MODEL_CACHE"
echo "  Output:    $CHECKPOINT_DIR"
echo "  Steps:     $STEPS (per layer)"
echo "  Batch:     $BATCH_SIZE x $SEQ_LEN"
echo "  DSA layers: $DSA_LAYERS"
echo "  S3:        ${S3_BUCKET:-disabled}"
echo ""

# ── Step 1: Download ───────────────────────────────────────
echo "=== Step 1/5: Download model ==="
if [ -f "$MODEL_CACHE/consolidated.safetensors.index.json" ]; then
    echo "  Model already downloaded at $MODEL_CACHE"
else
    echo "  Downloading from HuggingFace..."
    python3 "$SCRIPT_DIR/download_model.py" --target "$MODEL_CACHE" --repo "$HF_REPO"
fi

# ── Step 2: Data ───────────────────────────────────────────
echo ""
echo "=== Step 2/5: Prepare calibration data ==="
if [ ! -f "$DATA_DIR/wikitext-2-raw/wiki.train.raw" ]; then
    echo "  Downloading WikiText-2..."
    mkdir -p "$DATA_DIR"
    curl -L -o "$DATA_DIR/wikitext-2-raw.zip" \
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1.zip"
    unzip -o "$DATA_DIR/wikitext-2-raw.zip" -d "$DATA_DIR/"
    rm "$DATA_DIR/wikitext-2-raw.zip"
fi
echo "  Data ready at $DATA_DIR"

# ── Step 3: Train ──────────────────────────────────────────
echo ""
echo "=== Step 3/5: Recalibrate GDNP3 layers ==="
mkdir -p "$CHECKPOINT_DIR"

python3 "$SCRIPT_DIR/train_recalibrate.py" \
    --params "$MODEL_CACHE/params.json" \
    --weights "$MODEL_CACHE" \
    --output "$CHECKPOINT_DIR" \
    --data "$DATA_DIR/wikitext-2-raw" \
    --steps "$STEPS" \
    --batch-size "$BATCH_SIZE" \
    --seq-len "$SEQ_LEN" \
    --subsample-dim "$SUBSAMPLE_DIM" \
    --layers $DSA_LAYERS \
    --device mps \
    ${S3_BUCKET:+--s3-bucket "$S3_BUCKET"} \
    ${S3_PREFIX:+--s3-prefix "$S3_PREFIX/checkpoints"}

# ── Step 4: Eval (short lengths, MacBook) ──────────────────
echo ""
echo "=== Step 4/5: Run evaluations (MacBook: 4K-32K only) ==="
mkdir -p "$RESULTS_DIR"

python3 "$SCRIPT_DIR/eval_benchmarks.py" \
    --model "$CHECKPOINT_DIR" \
    --benchmarks ruler,mc \
    --output "$RESULTS_DIR" \
    --ruler-lengths 4096 8192 16384 32768 \
    --device mps

# ── Step 5: S3 sync ────────────────────────────────────────
echo ""
echo "=== Step 5/5: Sync to S3 ==="
if [ -n "$S3_BUCKET" ]; then
    python3 "$SCRIPT_DIR/s3_manager.py" sync \
        --local-dir "$CHECKPOINT_DIR" \
        --bucket "$S3_BUCKET" \
        --prefix "$S3_PREFIX"

    python3 "$SCRIPT_DIR/s3_manager.py" upload-results \
        --local-dir "$RESULTS_DIR" \
        --bucket "$S3_BUCKET" \
        --prefix "$S3_PREFIX"
else
    echo "  S3_BUCKET not set. Skipping sync."
    echo "  Set P3_S3_BUCKET env var to enable S3 sync."
fi

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Pipeline complete                                       ║"
echo "║                                                          ║"
echo "║  Next steps:                                             ║"
echo "║  1. Check training metrics: $CHECKPOINT_DIR/recalibration_metrics.json"
echo "║  2. Run long-length RULER on RunPod (see eval_benchmarks.py output)"
echo "║  3. Compare results vs original NemoChonk                 ║"
echo "╚══════════════════════════════════════════════════════════╝"
