#!/bin/bash
# RunPod GPU eval for GDNP3-grafted NemoChonk
# Adapts the p3-indep-eval patterns for the grafted model.
# 
# Usage: bash scripts/runpod_eval.sh
#
# Requires: runpodctl, AWS CLI with RunPod secrets, model checkpoints on S3
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

POD_NAME="nemochonk-gdnp3-eval-$(date +%Y%m%d-%H%M)"
POD_IMAGE="runpod/pytorch:1.4.1-cu1320-torch2130-ubuntu2404"
GPU_TYPE="1x H100 80GB SXM"
CONTAINER_DISK=300
RULER_COMMIT="db43f92"  # pinned NVIDIA RULER commit from p3-indep-eval
OLMES_COMMIT="5a51f502" # pinned OLMES commit

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  GDNP3 NemoChonk Eval — RunPod H100                     ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Pod:     $POD_NAME"
echo "GPU:     $GPU_TYPE"
echo "Disk:    ${CONTAINER_DISK}GB"
echo ""

# ── Step 1: Launch pod ────────────────────────────────────
echo "=== Launching RunPod pod ==="
runpodctl pod create \
  --name "$POD_NAME" \
  --imageName "$POD_IMAGE" \
  --gpuType "$GPU_TYPE" \
  --containerDiskSize "$CONTAINER_DISK" \
  --env "RUNPOD_SECRET_AWS_ACCESS_KEY_ID" \
  --env "RUNPOD_SECRET_AWS_SECRET_ACCESS_KEY" \
  --env "HF_TOKEN"

echo "Waiting for pod to be ready..."
sleep 30
POD_ID=$(runpodctl pod list --name "$POD_NAME" --format json | python3 -c "import sys,json; print(json.load(sys.stdin)[0]['id'])")
echo "Pod ID: $POD_ID"

# ── Step 2: Setup pod ──────────────────────────────────────
echo ""
echo "=== Setting up pod ==="
runpodctl exec "$POD_ID" -- bash -c '
set -e
echo "Installing dependencies..."

# Python deps
pip install --quiet torch transformers safetensors wandb datasets \
    lm-eval-harness olmes wonderwords nltk html2text beautifulsoup4 tenacity

# Clone RULER
git clone https://github.com/NVIDIA/RULER.git /workspace/RULER
cd /workspace/RULER && git checkout ${RULER_COMMIT}

# Clone OLMES
pip install --quiet "olmes@git+https://github.com/allenai/olmes.git@${OLMES_COMMIT}"

# Download model checkpoints from S3
echo "Downloading model from S3..."
aws s3 sync s3://${P3_S3_BUCKET:-p3state-runpod-storage}/nemochonk-gdnp3/checkpoints/ \
    /workspace/checkpoints/ --exclude "*" --include "*best.pt"

# Download original model (for comparison)
echo "Downloading original NemoChonk..."
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('mistralai/NemoChonk-Nano-95B-A7B-Preview',
    local_dir='/workspace/nemochonk-original', ignore_patterns=['*.msgpack'])
"

# Clone our repo
git clone https://github.com/arpit2412/nemochonk-gdnp3.git /workspace/nemochonk-gdnp3

echo "Setup complete."
'

# ── Step 3: Run eval ───────────────────────────────────────
echo ""
echo "=== Running evaluations ==="

# RULER NIAH (4K → 1M)
echo "Running RULER NIAH..."
runpodctl exec "$POD_ID" -- bash -c '
cd /workspace/nemochonk-gdnp3
PYTHONPATH=src python3 scripts/eval_benchmarks.py \
    --model /workspace/checkpoints \
    --benchmarks ruler \
    --output /workspace/results/ruler \
    --ruler-data /workspace/RULER/data \
    --device cuda
'

# MC STEM + Non-STEM
echo "Running MC benchmarks..."
runpodctl exec "$POD_ID" -- bash -c '
cd /workspace/nemochonk-gdnp3
PYTHONPATH=src python3 scripts/eval_benchmarks.py \
    --model /workspace/checkpoints \
    --benchmarks mc \
    --output /workspace/results/mc \
    --device cuda
'

# Math + Code
echo "Running Math + Code..."
runpodctl exec "$POD_ID" -- bash -c '
cd /workspace/nemochonk-gdnp3
PYTHONPATH=src python3 scripts/eval_benchmarks.py \
    --model /workspace/checkpoints \
    --benchmarks math,code \
    --output /workspace/results/math_code \
    --device cuda
'

# ── Step 4: Collect results ────────────────────────────────
echo ""
echo "=== Collecting results ==="
mkdir -p "$PROJECT_DIR/results/runpod_$(date +%Y%m%d_%H%M)"

# Rsync results back
runpodctl rsync "$POD_ID":/workspace/results/ \
    "$PROJECT_DIR/results/runpod_$(date +%Y%m%d_%H%M)/"

# ── Step 5: Teardown ────────────────────────────────────────
echo ""
echo "=== Tearing down pod ==="
runpodctl pod remove "$POD_ID"
echo "Pod removed."

echo ""
echo "Results saved to: $PROJECT_DIR/results/"
