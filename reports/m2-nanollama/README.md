# M2: from GPT-2-style to nanoLLaMA

**Result: nanoLLaMA (RMSNorm + SwiGLU + RoPE + GQA, no biases) ties M1 on loss and valid SQL. It reaches the loss
floor about 300 steps sooner, learns in-context copying about 300 steps sooner, and needs a 3× smaller KV cache.
It is slower per token in my unfused PyTorch code.**

Tag `m2` · Papers: Pre-LN (Xiong 2020), RMSNorm (Zhang & Sennrich 2019), GLU variants (Shazeer 2020),
RoFormer (Su 2021), GQA (Ainslie 2023), LLaMA (Touvron 2023)

Same data, tokenizer, model size and recipe as [M1](../m1-gpt-from-scratch/). Each LLaMA component is a flag on
the same model ([`config.py`](../../src/nanosql/model/config.py)). With every flag off, the model reproduces M1's
logits to 1e-5 and its greedy outputs token for token ([`test_reference.py`](../../tests/test_reference.py)).

**Why final loss ties.** [M1.5](../m1.5-gpt3-experiments/) found that this data has a loss floor of about 0.607,
reached already at about 11.5M params. No architecture can predict the generator's random choices, so M2 is judged
on how fast each model gets to the floor, its speed and memory, in-context learning, length generalisation and
stability.

## What was built

| concept | file | flag |
|---|---|---|
| RMSNorm: re-scale only, no centring or bias; computed in fp32 | [`rmsnorm.py`](../../src/nanosql/model/rmsnorm.py) | `use_rmsnorm` |
| SwiGLU: `w2(silu(w1 x) * w3 x)`, d_ff = 2/3·4d, same weight count | [`swiglu.py`](../../src/nanosql/model/swiglu.py) | `use_swiglu`, `d_ff` |
| RoPE: q and k rotated by position (adjacent-pair rotations); no position embedding | [`rope.py`](../../src/nanosql/model/rope.py) | `use_rope` |
| GQA: n_kv_head K/V heads shared by groups of query heads; `mha_to_gqa` pooling | [`attention.py`](../../src/nanosql/model/attention.py) | `n_kv_head` |
| KV cache: preallocated, stores n_kv_head heads (keys stored after RoPE) | [`kv_cache.py`](../../src/nanosql/model/kv_cache.py) | `generate(use_cache=True)` |
| assembly: `make_norm`, `make_mlp`, pre/post-norm, `bias` flag everywhere | [`block.py`](../../src/nanosql/model/block.py), [`gpt.py`](../../src/nanosql/model/gpt.py) | `prenorm`, `bias` |
| experiment runner, length eval, generation benchmark, plots | [`ablate.py`](../../scripts/ablate.py), [`eval_length.py`](../../scripts/eval_length.py), [`bench_generation.py`](../../scripts/bench_generation.py), [`plot_ablations.py`](../../scripts/plot_ablations.py) | [`configs/arch/`](../../configs/arch/) |

**Tests: 108**, up from 37 at the start of M2:
- **KV cache:** cached and uncached logits match at every step; greedy and sampled outputs are identical, including generations that slide past the 256-token window.
- **RoPE:** dot products depend only on relative position, rotation preserves norms, and it matches a complex-number implementation.
- **GQA:** matches MHA whose K/V heads are copied within each group.
- **Every flag:** each one alone, and full `llama()`, passes the causality and overfit-one-batch tests.

## Setup

- **Each run:** 2000 steps, 16k tokens per step, with a val-loss eval every 100 steps.
- **Seeds:** 2 per arm, and 3 for the baseline and the nanoLLaMA arm.
- **Hardware:** Kaggle T4s (fp16), 43 runs in total (39 + 4 for E6b).
- **Steps to floor** is the first eval where val loss ≤ 0.62.
- **What counts as a difference:** a difference counts only when it is larger than the spread between seeds.

## Results

### Capstone (E7): GPT-2 style vs nanoLLaMA

| | GPT-2 style (M1) | nanoLLaMA (2 K/V heads) |
|---|---|---|
| params | 11.53M | 10.23M (no position table, smaller K/V, no biases) |
| best val loss (3 seeds) | 0.6108 [0.6089–0.6130] | 0.6086 [0.6073–0.6098] |
| steps to floor | 1400 / 1400 / 1400 | **1100** [900–1300] |
| valid SQL (500 samples) | 98.7% | 99.5% |
| in-context copying appears (bursty data) | about step 700 | **about step 400** |
| loss on positions 128–255 when trained on 128 | N/A (no position 128+) | 0.632 (vs 0.594 trained on 256) |
| KV cache, batch 16 × 256 tokens | 72 MB | **24 MB** |
| training throughput (T4, fp16) | **89k tok/s** | 67k tok/s |
| peak training memory | **2.98 GB** | 3.54 GB |

![flags](flags.png)

### One flag at a time

| arm | best val loss | steps to floor | train tok/s | valid SQL | verdict |
|---|---|---|---|---|---|
| baseline (3 seeds) | 0.6108 [0.6089–0.6130] | 1400 | 88.9k | 98.7% | – |
| E1 RMSNorm | 0.6100 [0.6088–0.6112] | 1500 [1400–1600] | 78.7k | 98.6% | same loss, **11% slower** |
| E2 SwiGLU (d_ff 1024) | 0.6142 [0.6132–0.6152] | 1550 [1300–1800] | 84.9k | 99.0% | same or slightly worse at this scale |
| E4a RoPE | 0.6095 [0.6090–0.6100] | **1250** [1200–1300] | 72.3k | 98.9% | same loss, reaches the floor sooner |
| nanoLLaMA (all of them) | 0.6086 [0.6073–0.6098] | **1100** [900–1300] | 67.1k | 99.5% | same loss, reaches the floor soonest |

- **RMSNorm costs speed here, not loss.** `nn.LayerNorm` is one fused CUDA kernel. My RMSNorm is four PyTorch
  ops in fp32 (square, mean, rsqrt, multiply), and each one reads and writes the activations again. LLaMA gets
  its speedup from a fused kernel, not from the formula.
- **SwiGLU didn't help at 12M params on this data.** The paper's gains were on much larger models and data. The
  difference vs the baseline is at the edge of the seed spread.
- **RoPE is the component that matters most.** It alone gives most of nanoLLaMA's faster start. One plausible
  reason: SQL patterns such as an alias and its `JOIN … ON` clause sit at consistent *relative* distances, which
  is exactly what RoPE encodes.

### E3: KV cache

![kv cache](kv_cache.png)

| batch | 64 tokens | 128 | 255 |
|---|---|---|---|
| 1, GPT-2 style | ×1.0 | ×1.0 | ×1.0 |
| 16, GPT-2 style | ×1.3 | ×2.1 | **×4.4** |
| 16, nanoLLaMA | ×1.1 | ×1.5 | ×3.1 |

- **The cache only helps when the GPU has real work to do.** At batch 1, an 11M-param model's step is dominated
  by about 80 small kernel launches per token. Recomputing the whole context costs almost nothing extra, so the
  cache saves nothing (about 250 tok/s either way). At batch 16 the uncached cost grows with length, and the
  speedup grows with it, as predicted.
- **Outputs were identical** with and without the cache in all 30 configurations.
- **nanoLLaMA generates more slowly than GPT-2 style** (2.2k vs 3.9k tok/s at batch 16). It launches more small
  ops per layer: RoPE, an unfused RMSNorm, and the GQA `repeat_interleave`. Its smaller cache doesn't pay off at
  this size.

### E4: positions

**E4a.** RoPE ties on loss and reaches the floor about 150 steps sooner (see the table above).

**E4b: length generalisation.** Models trained on 128-token windows were evaluated on 256:

![length](length.png)

| trained on 128 | loss on positions 0–127 | loss on positions 128–255 |
|---|---|---|
| learned positions | 0.651 | N/A: there is no embedding for position 128+ |
| RoPE | 0.651 | **0.601** (a model trained on 256 gets 0.594) |
| nanoLLaMA | 0.647 | 0.632, getting worse from about position 180 |

- **RoPE extrapolates well here.** On positions it never saw, loss is only 0.007 above a model trained on them.
  It is lower than on positions 0–127 because later positions have more context to work with.
- **Full nanoLLaMA extrapolates worse than RoPE alone.** The difference is the other flags, but this experiment
  can't tell which one. That needs a follow-up.

**E4c: when in-context copying appears.** Bursty data from M1.5, K = 1, examples separated by newlines, measured
every 100 steps:

![icl](icl_vs_step.png)

| | copying appears at | seed 1 / seed 2 |
|---|---|---|
| GPT-2 style | about step 700 | 700 / 700–800 |
| RoPE | about step 500 | 600–700 / 400 |
| nanoLLaMA | **about step 400** | 400–500 / 400 |

**RoPE makes the copying ability appear sooner**, and the full LLaMA stack is earliest in both seeds. One
explanation: an induction head (the circuit that copies) needs "look at the token just after the previous
match", which is a *relative* offset, and RoPE builds relative offsets into every attention score. All three end
at 98–100%.

### E5: GQA

![gqa](gqa.png)

| K/V heads | params | best val loss | steps to floor | train tok/s | KV cache (batch 16 × 256) |
|---|---|---|---|---|---|
| 6 (plain multi-head) | 11.41M | 0.6077 [0.6074–0.6081] | 900 | 60.1k | 72 MB |
| 3 | 10.82M | 0.6089 [0.6080–0.6097] | 950 | 64.7k | 36 MB |
| 2 | 10.23M | 0.6086 [0.6073–0.6098] | 1100 | 67.1k | 24 MB |
| 1 (single K/V head) | 9.93M | 0.6082 [0.6073–0.6090] | 900 | 69.4k | **12 MB** |

- **Loss is the same all the way down to a single K/V head.** The cache shrinks by exactly 6/n_kv_head, and
  training speeds up 15% because the K/V projections are smaller. I expected 1 head to hurt; it didn't at this
  size.
- **Uptraining works fast.** Pooling a trained 6-head model's K/V heads into 2 groups gives val loss 1.43 right
  after the conversion (a fresh model starts at 7.6). It is back to 0.62 after 40 steps (2% of the original
  training) and reaches 0.611 by step 70. Training 2 heads from scratch reaches 0.609.

### E6: why Pre-LN?

![prenorm](prenorm.png)

| layers | norm | warmup | best val loss | val loss at step 200 | diverged |
|---|---|---|---|---|---|
| 6 | Post | 200 / 0 | 0.6108 / 0.6103 | 0.934 / 0.711 | no |
| 6 | Pre | 200 / 0 | 0.6089 / 0.6079 | 0.789 / 0.718 | no |
| 24 | Post | 200 / 0 | 0.6083 / **0.6075** | 0.808 / **0.693** | **no** |
| 24 | Pre | 200 / 0 | 0.6081 / 0.6097 | 0.794 / 0.916 | no |

**The prediction was wrong: Post-LN at 24 layers with no warmup trained fine.** It even had the lowest loss early on.
My first explanation was GPT-2's scaled residual init (each block starts close to the identity, the fix later
papers such as Admin and DeepNet propose for Post-LN) together with gradient clipping. **E6b tested that and
rejected it**:

| 24 layers, no warmup | val @100 | @200 | @500 | best val loss |
|---|---|---|---|---|
| Post-LN, GPT-2 init | 0.98 | 0.69 | 0.64 | 0.6075 |
| Post-LN, plain N(0, 0.02) init | 1.58 | 0.87 | 0.65 | 0.6084 |
| Post-LN, plain init, no clipping | 1.56 | 0.86 | 0.65 | 0.6095 |
| Pre-LN, GPT-2 init | 1.62 | 0.92 | 0.65 | 0.6097 |
| Pre-LN, plain init | 2.22 | 1.59 | 0.70 | 0.6177 |
| **Pre-LN, plain init, no clipping** | **4.38** | **3.42** | **1.73** | **0.6347** |

- **Post-LN is robust here even with every safeguard removed.** Its largest gradient norm stays below 4.
- **Pre-LN is the one that depends on the scaled init.** In Pre-LN nothing renormalises the residual stream
  between blocks, so 48 sublayers each adding a full-size N(0, 0.02) output make it grow with depth. The scaled
  init (÷√48) exists for exactly this, and without it and without clipping the run converges much more slowly.
- **The per-block gradient norms don't match Xiong's picture either.** At init, Post-LN's gradient is largest in
  the *first* block (2.7 vs 0.38 elsewhere). Xiong report gradients growing toward the output. My measurement is
  coarser (one norm per block, including the norm weights), so it may not be comparable.
- **Still open: why doesn't Post-LN fail here?** Untested candidates:
  - Adam with β2 = 0.95 (Xiong used 0.98): a shorter memory makes the early second-moment estimate less noisy,
    the issue RAdam (Liu 2020) links to warmup.
  - A small width (d = 384).
  - A peak learning rate of 6e-4.

  The paper's failures were on larger translation models.

## Predictions vs results

| prediction (written before running) | result |
|---|---|
| valid SQL about 98–99% for every arm | ✓ 97.5–99.5% |
| final loss within noise of the floor for every arm | ✓ 0.608–0.614 (SwiGLU at the edge) |
| E1 RMSNorm: same loss, same or faster | ✓ loss · ✗ **11% slower** (unfused) |
| E2 SwiGLU: same loss, maybe fewer steps to floor | ~ loss slightly worse · ✗ more steps |
| E3 KV cache: speedup grows with length, identical tokens | ✓ at batch 16 (×4.4), ✓ identical · ✗ no speedup at batch 1 |
| E4a RoPE: same loss, maybe faster to floor | ✓ · ✓ (1250 vs 1400) |
| E4b RoPE runs at 256 with some degradation, learned can't | ✓ (+0.007 only) · ✓ |
| E4c (open) | RoPE → copying appears about 300 steps sooner |
| E5 cache shrinks by 6/n_kv; loss same down to 2, maybe worse at 1; uptraining recovers fast | ✓ exact · ✓ not worse at 1 · ✓ 40 steps |
| E6 24 layers, no warmup: Post-LN bad or diverges | ✗ **trained fine, even without scaled init or clipping**; Pre-LN is the one that needs the scaled init |
| E7 tie on loss and valid SQL; nanoLLaMA wins on speed and KV memory | ✓ tie · ✓ memory (3×) · ✗ **slower** (unfused ops) |

## Reproduce

```bash
pytest                                                    # 108 tests
python scripts/save_reference.py                          # M1 reference outputs (needs the M1 checkpoint)
python scripts/build_data.py && python scripts/train_tokenizer.py && python scripts/build_bursty.py
python scripts/bench_generation.py                        # E3
python scripts/ablate.py baseline E1 E2 E4a E4b E4c E5 E6 E6b   # every arm x seed + evals (~8 T4-hours)
python scripts/plot_ablations.py                          # summary.json + charts
```

On Kaggle, split across 2 GPUs per session: `CUDA_VISIBLE_DEVICES=0 python scripts/ablate.py … &`
`CUDA_VISIBLE_DEVICES=1 python scripts/ablate.py … &` (see `kaggle/run.py --account`).
