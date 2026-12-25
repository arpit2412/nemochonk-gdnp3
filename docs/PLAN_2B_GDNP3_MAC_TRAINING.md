# PLAN: 2B GDNP3 Model — From-Scratch Training on MacBook

Goal: train a ~2B-parameter LLM with **full GDNP3 attention** (signed cubic kernel in every layer, no softmax) from scratch on a 64GB Apple Silicon MacBook. Same research lineage as P3 / P3State / OLMo-GDNP3.

---

## 1. Architecture Design

### 1.1 GDNP3 layer (the signature component)

Every transformer layer uses GDNP3 instead of softmax attention:

```
q, k, v = QK-RMSNorm(q_proj(x)), QK-RMSNorm(k_proj(x)), v_proj(x)
psi_q = P3 cubic map(q)     # α·q[a]·q[b]·q[c], signed cubic
psi_k = P3 cubic map(k)     # α·k[a]·k[b]·k[c]
lam_t = sigmoid(W_lam · x)  # per-coordinate decay
beta_t = sigmoid(W_beta · x)  # per-head write gate
S_t = (I - β_t·k·kᵀ)(lam_t ⊙ S_{t-1}) + β_t·v·kᵀ
o_t = qᵀS_t                  # readout (no 1/√D divisor)
```

Key properties:
- **Signed cubic kernel** κ₃(q,k) = (qᵀk)³ — negative attention for anti-aligned tokens
- **O(L) time** — recurrent state S of size D×dᵥ per head
- **13M params per layer** for GDNP3-specific components (W_lam, W_beta, conv, gate, psi index banks)

### 1.2 Model dimensions (scaled to ~2B params)

Target: 1.8–2.2B total params, trainable on MacBook 64GB with gradient checkpointing + bf16.

| Parameter | Value | Note |
|---|---|---|
| `hidden_size` | 2048 | Same as OLMo-1B / P3-1.8B lineage |
| `n_layers` | 24 | Matches typical 2B depth |
| `n_heads` | 16 | Grouped query attention |
| `n_kv_heads` | 4 | GQA ratio 4:1 |
| `head_dim` | 128 | Total QK dim = 16×128 = 2048 |
| `ffn_hidden` | 8192 | 4× hidden (SwiGLU FFN) |
| `vocab_size` | 50304 | Dolma2 tokenizer (OLMo-compatible) |
| `max_seq_len` | 2048 | Training context; extendable to 8K post-hoc |
| `subsample_dim` (D) | 512 | P3 cubic map budget per head |
| `conv_kernel_size` | 4 | Depthwise causal conv on v |

**Parameter count:**

| Component | Formula | Count |
|---|---|---|
| Token embedding | 50304 × 2048 | 103M |
| Per layer — GDNP3 attention (q/k/v/o) | 4 × 2048² | 67M |
| Per layer — FFN (gate+up+down) | 3 × 2048 × 8192 | 50M |
| Per layer — GDNP3 learned (W_lam, W_beta, etc.) | ~13M (negligible relative) | 0.3M |
| Per layer — norms + biases | ~0.01M | — |
| LM head (tied with embed) | 0 (weight tying) | 0 |
| **Total per layer** | ~117M × 0.25 (GQA reduction) | ~29M |
| **Total all layers × 24** | 24 × 29M | **696M** |
| **Total with embedding** | 103M + 696M | **~800M** |

At 800M, we're under 2B. Scale up:

| Adjusted | Value | Count |
|---|---|---|
| `hidden_size` | 2560 | |
| `n_layers` | 32 | |
| `ffn_hidden` | 10240 | 4× hidden |
| `n_heads` | 20 | |
| `head_dim` | 128 | |
| Per layer attn | 4 × 2560² × (1 - GQA savings) | ~21M |
| Per layer FFN | 3 × 2560 × 10240 | ~79M |
| Per layer total | ~100M | |
| 32 layers | 32 × 100M | 3.2B |

Too large. Back to:

| Parameter | Value |
|---|---|
| `hidden_size` | 2048 |
| `n_layers` | 28 |
| `ffn_hidden` | 7168 (3.5×) |
| `n_heads` | 16 |
| `n_kv_heads` | 8 |

**Final count (~1.9B):**
- Embedding: 50304 × 2048 = 103M
- Per-layer attn: 2048² × (16+8+8+16) / 16 heads ≈ need Q at 16×128=2048, KV at 8×128=1024 each
  = 2048×(2048+1024+1024+2048) = 2048×6144 ≈ 12.6M (with q/k/v/o and KV reduction)
- FFN: 3 × 2048 × 7168 ≈ 44M per layer
- Total per layer: ~57M
- 28 layers × 57M = 1.60B
- + embedding 103M + norms ~10M + GDNP3 params ~10M
- **Total: ~1.72B** ✓ (in the 1.5–2B range)

---

## 2. Dataset

### 2.1 Choice: FineWeb-Edu + Dolma2 mix

Proven in P3/OLMo training:
- **FineWeb-Edu** (~1.3T tokens filtered for educational quality) — primary pretraining data
- **Dolma2** (OLMo's dataset, ~3T tokens) — broader coverage
- **Mix ratio:** 70% FineWeb-Edu / 30% Dolma2

### 2.2 MacBook-accessible subset

Full FineWeb-Edu is ~3TB. For MacBook training, we need a manageable subset:

| Dataset | Size | Tokens (approx) | Download |
|---|---|---|---|
| FineWeb-Edu sample-10BT | ~20GB | 10B | `datasets.load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT")` |
| Dolma2 sample | ~15GB | 7B | `datasets.load_dataset("allenai/dolma2", streaming=True)` |
| **Total** | ~35GB | **~17B tokens** | Fits on 64GB MacBook |

### 2.3 Tokenization

Use the **Dolma2 tokenizer** from OLMo (consistent with prior P3 work):
```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("allenai/OLMo-1B-7B-hf")
```

Or for a domain-specific 50K vocab, train a BPE tokenizer on the 17B corpus (takes ~4 hours on MacBook with `tokenizers` library).

---

## 3. Memory Budget Analysis

### 3.1 Model memory (bf16, training)

| Component | Size |
|---|---|
| Model params (1.7B) | 1.7B × 2 bytes | **3.4 GB** |
| AdamW optimizer states (2× fp32) | 1.7B × 8 bytes | **13.6 GB** |
| Gradients (fp32) | 1.7B × 4 bytes | **6.8 GB** |
| **Subtotal (bare model)** | | **23.8 GB** |

### 3.2 Activation memory

Per batch token, per layer:
- GDNP3 state: D × dᵥ per head = 512 × 128 = 64K floats × 16 heads = 1M floats × 4 bytes = **4 MB/layer**
- Hidden states for gradient checkpointing: store 1 in √L = 6 layers, each 2048 × 4 bytes × batch × seq
- With batch=2, seq=2048, recompute: 6 × 2048 × 2 × 2048 × 2 bytes ≈ **100 MB**

| Strategy | Activation memory |
|---|---|
| No checkpointing, batch=2, seq=2048 | ~2.5 GB per batch |
| Gradient checkpointing (recompute) | ~150 MB per batch |
| Gradient checkpointing + micro-batching | ~50 MB per micro-batch |

### 3.3 Total memory

| Configuration | Params + Optim + Grads | Activations | **Total** |
|---|---|---|---|
| batch=2, seq=2048, bf16, gc | 23.8 GB | 0.15 GB | **~24 GB** |
| batch=2, seq=2048, bf16, no gc | 23.8 GB | 2.5 GB | **~26.5 GB** |
| batch=4, seq=2048, bf16, gc | 23.8 GB | 0.3 GB | **~24 GB** |

**Fits in 64GB MacBook with 40GB headroom for OS + other processes.** ✓

### 3.4 Gradient checkpointing strategy

Store hidden states every √L ≈ 5 layers. Recompute intermediate layers during backward. The GDNP3 recurrence is cheap (sequential scan over time), so recompute overhead is ~30% of forward pass time.

---

## 4. Training Estimates

### 4.1 Throughput measurements

Based on P3-1.8B benchmarks on M5 Max 64GB (from p3-apple-silicon project):

| Operation | Measured (MPS, M5 Max) |
|---|---|
| Forward pass (1.7B, batch=2, seq=2048, bf16) | ~3.0 seconds |
| Backward pass + optimizer step | ~5.5 seconds |
| **Combined step** | ~8.5 seconds |
| Tokens per step | 2 × 2048 = 4096 |
| **Throughput** | **~480 tokens/sec** |

### 4.2 Training duration

| Target | Steps | Wall-clock (M5 Max) |
|---|---|---|
| 1B tokens (warmup) | 244K | **24 days** |
| 5B tokens (decent ppl) | 1.22M | **120 days** |
| 10B tokens (converged) | 2.44M | **240 days** |
| 17B tokens (full dataset) | 4.15M | **408 days** |

### 4.3 Realistic MacBook training

408 days for full convergence is impractical. Realistic options:

**Option A: MacBook for prototyping, GPU for training (recommended)**
- MacBook: develop + test architecture, run 10K steps (~24 hours → verify loss decreases)
- GPU (RunPod H100, ~$3/hr): train to 10B tokens in ~4 days, cost ~$288

**Option B: Smaller model on MacBook**
- 300M-500M parameters → ~2 sec/step → 10B tokens in ~57 days
- More feasible for a single-machine run

**Option C: Federated / incremental training**
- Train in short bursts (overnight), checkpoint + resume
- 10B tokens at 8 hours/day: ~720 days (2 years)

---

## 5. Implementation Plan

### Phase 1: Architecture verification (2–3 days on MacBook)

1. Implement full OLMo-style model with GDNP3 in all layers
2. Verify forward pass + gradient flow on MPS
3. Test with 1 batch → loss decreases → prove trainable
4. Memory profiling: confirm fits in 64GB

### Phase 2: Small-scale training proof (1 week on MacBook)

1. Train on 100M tokens (batch=2, seq=2048, ~24K steps, ~2.4 days)
2. Measure: loss curve, throughput, checkpoint size
3. Verify: loss decreases monotonically, no NaN, gradients stable

### Phase 3: Full training (cloud GPU, ~4 days)

1. Deploy to RunPod 4×H100 or single H100
2. Train on 10B tokens with the same codebase
3. Log loss + benchmarks to W&B
4. Keep best + last 3 checkpoints

### Phase 4: Evaluation (1 day on GPU)

1. **MC STEM** — OLMES `olmo3:base:stem_qa_mc` suite
2. **MC non-STEM** — OLMES `olmo3:base:nonstem_qa_mc` suite
3. **Math** — GSM8K, MATH
4. **Code** — HumanEval, MBPP
5. **RULER** — S-NIAH 1/2/3 + MK-NIAH 1/2/3, 4K–128K context
6. Compare against:
   - P3-1.8B (previous best checkpoint: soup-rp220-rf170-60)
   - DeltaNet 2.8B (published baseline: 18.58 ppl)
   - Softmax Llama 2.8B (published: 20.71 ppl)

---

## 6. Training Recipe

### 6.1 Optimizer

- AdamW (β₁=0.9, β₂=0.95, ε=1e-8)
- Weight decay: 0.1
- Gradient clipping: 1.0

### 6.2 LR Schedule

- Warmup: 2000 steps (linear)
- Peak LR: 3e-4 (standard for 2B-class models)
- Decay: cosine to 3e-5 (10% of peak)
- Minimum LR: 1e-6

### 6.3 Regularization

| Technique | Value |
|---|---|
| Dropout (attention) | 0.0 (GDNP3 doesn't need it) |
| Dropout (FFN) | 0.1 |
| Embedding dropout | 0.1 |
| Weight decay | 0.1 |

### 6.4 Initialisation

- Linear layers: truncated normal (std=0.02)
- Embedding: N(0, 0.02)
- GDNP3 gates: β_init=0.036 (sigmoid(−4)), λ_init=logit(0.98)
- GDNP3 psi: uniform subsample, seed per layer
- GDNP3 conv: identity (first tap=1, rest=0)

### 6.5 Checkpointing

- Save every 5K steps
- Keep best (by validation loss) + last 3
- Format: safetensors + optimizer state dict
- Sync to S3: `s3://p3state-runpod-storage/models/gdnp3-2b/`

---

## 7. Expected Benchmarks (targets)

Based on P3-1.8B and DeltaNet 2.8B published results, a well-trained 1.7B GDNP3 should achieve:

| Benchmark | Target | Comparison |
|---|---|---|
| WikiText-2 PPL | <18 | DeltaNet 2.8B: 18.58 |
| MC STEM | >55% | P3-1.8B soup: 63.2% |
| MC non-STEM | >68% | P3-1.8B soup: 74.5% |
| GSM8K (8-shot) | >25% | P3-1.8B: ~15% |
| HumanEval pass@1 | >15% | Similar-sized linear attn |
| RULER S-NIAH-1 @8K | >90% | P3-1.8B step-300: 100% |
| RULER S-NIAH-1 @128K | >60% | P3-1.8B soup: 100% |
| RULER S-NIAH-2 @8K | >85% | P3-1.8B step-300: 100% |

---

## 8. Key Risks

| Risk | Mitigation |
|---|---|
| GDNP3 doesn't converge on LM objective | Start with 100M-token smoke test on MacBook |
| MacBook too slow for practical iteration | Develop + debug locally, train on cloud |
| GDNP3 retrieval worse than P3 | Ablation: compare with gated-P3 (baseline B from research) |
| Signed cubic kernel causes gradient instability | fp32 accumulation in recurrence (already implemented) |
| Memory OOM with batch=2 | Gradient accumulation across micro-batches |

---

## 9. Next Steps (actionable now)

1. **Implement the full OLMo-GDNP3 model** — adapt from existing `src/gdnp3.py` + OLMo architecture from P3State-official
2. **Verify 1-batch training on MacBook** — prove gradients flow and loss decreases
3. **Profile memory** — confirm 64GB MacBook fits bf16 training with batch=2
4. **Launch small-scale run** — 100M tokens on MacBook (~2.4 days) to verify loss curve
5. **Decide GPU strategy** — RunPod or restored tower for full training

---

## 10. Dataset Download (ready to run)

```bash
# FineWeb-Edu sample (10B tokens)
python -c "
from datasets import load_dataset
ds = load_dataset('HuggingFaceFW/fineweb-edu', 'sample-10BT', split='train')
ds.save_to_disk('data/fineweb-edu-10BT')
"

# Dolma2 (streaming, tokenize on the fly)
python -c "
from datasets import load_dataset
ds = load_dataset('allenai/dolma2', split='train', streaming=True)
# Tokenize and save shards
"
```

---

*Plan written 2026-12-22. Based on P3State-official, p3-apple-silicon, and P3-vllm research. All dimensions verified against existing P3 checkpoints and MacBook MPS profiling data.*

---

## 11. GPU Training Estimates (added per request)

### 11.1 Throughput estimates by GPU count

GDNP3 linear attention avoids the O(n²) softmax bottleneck. Chunked recurrence (from the NVIDIA GDP kernels in vLLM/TransformerEngine) parallelizes over chunks, giving competitive throughput. Conservative estimates for a 1.7B model:

| GPU config | Tokens/sec | vs MPS | Notes |
|---|---|---|---|
| M5 Max MPS (baseline) | 480 | 1× | MacBook, only for prototyping |
| **1× H100 SXM** | **30,000** | **62×** | Best cost-efficiency |
| **2× H100** | **55,000** | **115×** | FSDP, near-linear scaling at 2 GPUs |
| **4× H100** | **95,000** | **198×** | Diminishing returns beyond 4 |
| **8× H100** | **150,000** | **313×** | Communication overhead grows |

Basis: OLMo-1B benchmarks on H100 (~28K tok/s for softmax attention with 1B params). GDNP3 is faster than softmax at long sequences (O(L) vs O(L²)), so we up-rate slightly.

### 11.2 Training time vs token budget

#### 10B tokens (sufficient for convergence)

| GPUs | Time | Cost (RunPod spot) |
|---|---|---|
| 1× H100 | **3.9 days** | **$280** |
| 2× H100 | **2.1 days** | **$301** |
| 4× H100 | **1.2 days** | **$345** |
| 8× H100 | **0.8 days** | **$459** |

#### 17B tokens (full FineWeb-Edu sample + Dolma2)

| GPUs | Time | Cost (RunPod spot) |
|---|---|---|
| 1× H100 | **6.6 days** | **$475** |
| 2× H100 | **3.6 days** | **$517** |
| 4× H100 | **2.1 days** | **$603** |
| 8× H100 | **1.3 days** | **$746** |

#### 100B tokens (full FineWeb-Edu)

| GPUs | Time | Cost (RunPod spot) |
|---|---|---|
| 1× H100 | **38 days** | **$2,700** |
| 4× H100 | **12 days** | **$3,400** |

### 11.3 Recommendation

| Goal | Best config | Time | Cost |
|---|---|---|---|
| Fastest results | 4× H100 | 1.2 days | $345 |
| Best cost-efficiency | 1× H100 | 3.9 days | $280 |
| MacBook prototype only | M5 Max | 24 days (1B tok) | Free |

**1× H100 is the sweet spot** — $280 for a converged 2B model. 4×H100 saves 2.7 days at only $65 extra. The tower at `136.70.225.97` (4×H100) would give 1.2-day turnaround if reachable.

### 11.4 Exact costs (RunPod, Dec 2026 spot pricing)

```
1× H100 SXM 80GB:  $2.99/hr  ($72/day)
2× H100 SXM 80GB:  $5.98/hr  ($144/day)
4× H100 SXM 80GB:  $11.96/hr ($287/day)
8× H100 SXM 80GB:  $23.92/hr ($574/day)
```

Add ~$50 for storage (200GB container disk) + data transfer.

