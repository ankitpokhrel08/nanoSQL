# nanoSQL

A text-to-SQL language model built from scratch, one paper at a time. Every paper adds a module or a config flag
to the same model. The database acts as the referee: a query counts as correct when it runs and returns the
right result.

| milestone | tag | result |
|---|---|---|
| M1 GPT-2-style model from scratch | [`m1-gpt-from-scratch`](../../releases/tag/m1-gpt-from-scratch) | 98.6% valid SQL |
| M1.5 GPT-3 experiments: ICL, bursty data, scaling, log-prob reranking | [`m1.5-gpt3-experiments`](../../tree/m1.5-gpt3-experiments) | [results](#what-gpt-3-taught-me-on-a-12m-model) |
| M2 modern architecture (pre-norm, RMSNorm, RoPE, SwiGLU, GQA, KV cache) | – | in progress |

## M1: GPT-2-style model from scratch → valid SQL

Papers: Transformer (Vaswani 2017) · GPT-1 (Radford 2018) · GPT-2 (Radford 2019) · BPE (Sennrich 2015)

An 11.5M-parameter decoder-only Transformer and a byte-level BPE tokenizer, both written from scratch and trained
on 180k synthetic SQL queries for a toy shop database. The model is unconditional: it generates SQL with no
question as input. Its only job at this stage is to learn the language of SQL for one schema.

### Results

500 samples generated from `<|endoftext|>` (temperature 1.0, top-k 50), each executed on `shop.db`:

| metric | value |
|---|---|
| valid SQL (executes) | **98.6%** |
| novel + valid (not in train set) | 84.0% |
| verbatim copies of train queries | 14.6% |
| unique | 100% |
| non-empty result (of valid) | 90.5% |
| level mix L1/L2/L3/L4 | 33 / 24 / 27 / 16% (corpus: 38 / 24 / 23 / 16%) |

![M1 training](assets/m1-training.png)

Training ran on one Kaggle T4 for about 58 min (5000 steps × 16k tokens):

| step | 0 | 500 | 1000 | 2000 | 3000 | 4000 | 5000 |
|---|---|---|---|---|---|---|---|
| val loss | 7.65 | – | 0.634 | 0.616 | 0.616 | 0.612 | 0.612 |
| valid SQL (100 samples) | 0% | 91% | 96% | 99% | 97% | 97% | 100% |

- The model writes valid SQL after 500 steps. The rest of training improves loss only slightly.
- There is no overfitting after about 14 epochs: final train loss is 0.604 vs val 0.612. Train and val share no
  query *skeletons* (the query with its literal values blanked out), so the low val loss means it learned
  query structure rather than memorising queries.
- Initial loss is 7.65 ≈ ln(2048), as expected for uniform predictions at init.

**Held-out completion.** The model gets the first half of 500 val queries (query shapes it never saw in training)
and writes the rest:

| | L1 | L2 | L3 | L4 | all |
|---|---|---|---|---|---|
| completion executes | 99.0% | 98.3% | 100% | 100% | **99.2%** |
| completion == original | 0% | 0% | 0% | 1.4% | 0.2% |

Exact match is ~0% because a prefix such as `SELECT name FROM customers WHERE` has many valid continuations. Exact
match only becomes meaningful once a question pins the answer down. Spider and BIRD need that question → SQL
setup, so they start at M4.

**Errors (7/500):** 3 times the model used an alias it never joined, e.g.
`FROM order_items oi JOIN customers c ON o.customer_id = c.id` (no `orders o`). That is a schema-linking error
already at 12M params. The other errors were empty value slots (`order_id = FROM`) and an unbalanced `)`.

### Tokenizer

Byte-level BPE with the GPT-2 pre-split regex, vocab 2048, **3.95 bytes/token** on SQL.

- The corpus runs out of merges at ~2086. The regex never merges across letter, digit and punctuation
  boundaries, and SQL has few distinct chunks, so a vocab of 4096 cannot be reached.
- 40/47 probed pieces are single tokens: ` FROM`, ` WHERE`, ` JOIN`, ` GROUP`, ` HAVING`, ` >=`, `(*)`,
  ` customers` …
- `_` is punctuation to the regex: `customer_id` → ` customer` `_` `id`, `order_items` → ` order` `_` `items`.
- Quotes never merge with the literal they enclose: `'Kathmandu'` → ` '` `Kathmandu` `'`.
- GPT-2's contraction rule (`'s`, `'t`, …) can split string literals: in `('shipped'` the model sees `'s` `hipped`.

### Model

| | |
|---|---|
| layers / heads / d_model | 6 / 6 / 384 |
| context | 256 |
| params | 11.53M (`12·L·d² + V·d + T·d` + biases/LN, tied embeddings) |
| norm | pre-norm LayerNorm + final LN |
| MLP | 4d, GELU |
| positions | learned |
| init | N(0, 0.02); residual projections N(0, 0.02/√(2L)) |
| optimiser | AdamW (0.9, 0.95), wd 0.1 on matrices, lr 6e-4 → 6e-5 cosine, 200 warmup, clip 1.0 |
| precision | fp16 + GradScaler (T4), bf16 on Ampere+, fp32 on mps/cpu |

### Data

`shop.db` is a SQLite database: customers (200), products (100), orders (1000), order_items (3000), built with
fixed seeds. The generator samples templates at four levels. **Every query is executed** and kept only if it
runs; duplicates are removed. Queries are split into train/val by skeleton hash, so val contains only unseen
query shapes.

| level | pattern | share |
|---|---|---|
| 1 | single table, WHERE / ORDER BY / LIMIT | 38% |
| 2 | aggregates, GROUP BY / HAVING | 24% |
| 3 | two-table JOIN, LEFT JOIN anti-join | 23% |
| 4 | 3–4-table joins, scalar / IN / EXISTS subqueries | 16% |

200k unique queries · 116 chars on average · 179,894 train / 20,106 val.

## What GPT-3 taught me, on a 12M model

Paper: GPT-3 (Brown 2020). GPT-3 adds no architecture, only scale, in-context learning and evaluation tricks.
So this section is experiments on the M1 model, not new modules.

### 0. M1 follow-ups: memorisation has a baseline

I re-ran M1 (same config and seed) with 500 samples per eval point instead of 100 (final val loss 0.610, 98.8% valid).

![novelty](assets/gpt3-novelty.png)

| | value |
|---|---|
| fresh *generator* queries already in train.txt (1000 draws) | **30.3%** (L1 22 / L2 40 / L3 33 / L4 27%) |
| model samples verbatim in train.txt (500, final) | **12.2%** (9–13% at every eval point after step 500) |
| novel + valid | 78% at step 500 → 85–89% from step 1000 |
| non-empty result (of valid) | 90.7% |
| invalid, by level | L1 3/166 · L2 1/113 · L3 2/143 · L4 **0/78** |

- **The model copies train queries less often than its own data source does.** A perfect sampler of the
  generator's distribution would reproduce a train query 30% of the time, because short queries have few
  possible values. The model does it 12% of the time. The 14.6% "memorised" in M1 was never memorisation. The
  likely cause is that the model's distribution is slightly flatter than the generator's on the most common
  queries, but I have not tested that.
- **Errors are local slips, not failures to compose.** L4 (multi-join, subqueries) had zero errors. The 6 failures
  were spread over L1–L3: an alias that was never joined, a value slot left empty, an unbalanced `)`.

### 1. In-context learning K-sweep (mini Fig 1.2): flat, as expected

The prompt is K copies of `SELECT name FROM customers WHERE city = '<c>'`, then the open prefix `... city =`.
The metric is the share of 200 samples that pick the context city, averaged over all 8 cities. With K = 0 this
is just the model's prior, which is ≈ 1/8. Only the final query is executed.

![icl](assets/gpt3-icl.png)

| | K=0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| M1 step 500, `<eot>` between examples | 11.9% | 12.1 | 13.9 | 11.8 | 12.9 |
| M1 final, `<eot>` | 11.5% | 11.3 | 10.5 | 9.8 | 10.5 |
| M1 final, newline | 11.5% | 10.8 | 9.6 | 9.4 | 7.9 |

M1 ignores its context. Every training document is a single query, so the text before an `<|endoftext|>` never
helps predict the text after it, and the model learned to treat `<|endoftext|>` as a hard reset.

### 2. Bursty data makes in-context copying appear

New corpus: **30% of documents are bursty**, meaning 3–5 newline-separated queries in one document. Half of them
use the same city throughout, the other half the same table (`scripts/build_bursty.py`). The rest is the M1
corpus. Same 12M config and tokenizer, 1500 steps.

| | K=0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| bursty, `<eot>` between examples | 12.6% | 12.2 | 14.1 | 12.2 | 14.8 |
| **bursty, newline between examples** | 12.6% | **99.6** | **99.6** | **99.8** | **99.4** |
| bursty at step 500, newline | 11.4% | 15.7 | 13.4 | 13.4 | 12.9 |

- **Yes, in-context copying appears from the data structure alone** (Chan et al. 2022). The same architecture
  went from ignoring the context to copying it 99.6% of the time once related tokens co-occur inside one
  document. Validity stays at 99%, and unconditional generation is unaffected (97% valid at step 1500 vs 98% for M1).
- **What it learned is "copy within a document", not "copy from the prompt".** Put `<|endoftext|>` between the same
  examples and the effect disappears. This explains why GPT-3's few-shot prompts are written as one document.
- **It appears suddenly.** There is no copying at step 500 and it is saturated by step 1500, which matches the
  induction-head phase change (Olsson 2022). I did not pin down the exact step.
- **One example is enough.** The curve is a step at K = 1, not GPT-3's gradual rise, because copying a city is
  a much easier task than the ones in Fig 1.2.

### 3. Mini scaling study (mini Fig 3.1): the data floor arrives early

Four sizes, with the same data, tokenizer and recipe: 2000 steps (33M tokens, about 5.6 epochs). C = 6·N·D.

![scaling](assets/gpt3-scaling.png)

| params | 0.9M | 3.0M | 11.5M | 32.7M |
|---|---|---|---|---|
| layers / d_model | 3 / 128 | 3 / 256 | 6 / 384 | 10 / 512 |
| best val loss | 0.635 | 0.618 | **0.609** | 0.610 |
| above the fitted floor | 0.028 | 0.011 | 0.002 | 0.003 |
| T4 time (incl. evals) | 2.3 min | 2.7 min | 7.7 min | 17.6 min |

- **The fit is L(N) = 0.607 + A·N^−0.71.** The curve has a power-law *shape*: excess loss falls about 2.6× from
  0.9M to 3M. But four points with the last two inside eval noise is weak evidence.
- **The floor is about 0.607 nats/token.** It is the generator's randomness (which literal, which column, which
  `LIMIT`), which no model can predict. 11.5M is already within 0.002 of it, and 32.7M is no better and slightly
  overfit (train 0.608 / val 0.613). Making the model bigger cannot help once the data has nothing more to give,
  which is why GPT-3 / Kaplan scale data together with parameters.
- **The compute-efficient frontier is made of small models.** At each compute budget, the best loss comes from
  the smallest model that has not yet plateaued: 0.9M up to about 1.5·10¹⁴ FLOPs, then 3M, then 11.5M. 32.7M is
  never on the frontier.

### 4. Log-probability reranking (GPT-3's multiple-choice trick)

`score(prompt, completion)` returns the sum and the per-token mean of log p, including the final `<|endoftext|>`.
That way a query that stops too early is penalised.

The test uses 200 held-out val prefixes (the first half of each query), with 5 samples each, and measures how often
the chosen completion executes:

| | M1 final | M1 step 500 |
|---|---|---|
| random pick (expected) | 99.4% | 92.1% |
| top by mean log p | 99.5% | 94.5% |
| **top by sum log p** | **100%** | **96.0%** |
| bottom by mean log p | 98.0% | 86.5% |
| at least one of 5 executes | 100% | 100% |
| prompts with mixed valid/invalid candidates | 6 | 59 (random 73% → top-mean 81%) |

- **Reranking helps, but there is little left to gain on a strong model.** On M1 final, only 6 of 200 prompts had
  anything to rerank. On the weaker step-500 model, reranking by the sum closes half of the gap between a random
  pick and the best of 5 (92 → 96 out of 100).
- **Sum beats the length-normalised mean here.** The sum favours shorter completions, and a shorter completion
  has fewer places to make a mistake. The two scores separate valid from invalid completions only weakly: mean
  log p is −0.81 for valid and −0.89 for invalid.

## Try it

```bash
uv venv && uv pip install -e ".[dev]"
python scripts/build_data.py --n 1000                     # shop.db (the queries need it to run)
# download model.pt + sql_2048.json from the m1 release:
mkdir -p artifacts/runs/pretrain/gpt2_sql/checkpoints artifacts/tokenizers
gh release download m1-gpt-from-scratch -p model.pt -O artifacts/runs/pretrain/gpt2_sql/checkpoints/best.pt
gh release download m1-gpt-from-scratch -p sql_2048.json -O artifacts/tokenizers/sql_2048.json

python scripts/generate.py                                # interactive: type a prefix, get SQL + rows
python scripts/generate.py --prompt "SELECT c.city" -n 5
```

Or open `notebooks/gpt2_sql.ipynb` (`uv pip install -e ".[notebook]"`): completion, temperature, tokenization,
next-token probabilities, curves.

## Reproduce

```bash
pytest                                                    # 37 tests: attention vs SDPA, causal mask, BPE, init, overfit-one-batch, data
python scripts/build_data.py                              # shop.db + 200k queries (deterministic)
python scripts/train_tokenizer.py                         # BPE, vocab 2048
python scripts/train.py configs/pretrain/gpt2_sql.py      # any field overridable: --max_steps=500
python scripts/evaluate.py artifacts/runs/pretrain/gpt2_sql/checkpoints/best.pt --n 500   # + held-out completion
python scripts/plot_run.py artifacts/runs/pretrain/gpt2_sql

# GPT-3 experiments (outputs: artifacts/experiments/)
python scripts/train.py configs/pretrain/gpt2_sql.py --run_name=pretrain/gpt2_sql_eval500 --sql_eval_samples=500 --checkpoint_steps="(500,)"
python scripts/copy_baseline.py --n 1000
python scripts/build_bursty.py && python scripts/train.py configs/pretrain/bursty_sql.py
python scripts/icl_sweep.py --ckpt m1_step500=<run>/checkpoints/step_000500.pt m1_final=<run>/checkpoints/best.pt \
  bursty_step500=<bursty>/checkpoints/step_000500.pt bursty_final=<bursty>/checkpoints/best.pt --plot
for s in 1m 3m 12m 30m; do python scripts/train.py configs/scaling/sql_$s.py; done; python scripts/plot_scaling.py
python scripts/rerank.py <run>/checkpoints/best.pt --label m1_final
```

On a Kaggle GPU (token in `.kaggle/access_token`):

```bash
python kaggle/run.py --name gpt2-sql \
  "python scripts/build_data.py" "python scripts/train_tokenizer.py" \
  "python scripts/train.py configs/pretrain/gpt2_sql.py"
```

## Layout

```
src/nanosql/   tokenizer/ (BPE) · model/ (GPT) · data/ (DB, generator, bursty docs) · training/ ·
               evaluation/ (validity, ICL probe, log-prob scoring) · viz.py
configs/       one file per experiment: pretrain/ · scaling/
scripts/       build_data · build_bursty · train_tokenizer · train · evaluate · generate · plot_run ·
               copy_baseline · icl_sweep · plot_scaling · rerank
notebooks/     interactive exploration of a trained model
kaggle/        run any pipeline on a Kaggle GPU
tests/
artifacts/     generated data, tokenizers, runs, experiments (gitignored)
```

