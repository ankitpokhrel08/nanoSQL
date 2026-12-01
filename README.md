# nanoSQL

A text-to-SQL language model built from scratch, one paper at a time. Every paper adds a module or a config flag
to the same model. The database acts as the referee: a query counts as correct when it runs and returns the
right result.

| milestone | tag | result |
|---|---|---|
| M1 GPT-2-style model from scratch | [`m1-gpt-from-scratch`](../../releases/tag/m1-gpt-from-scratch) | 98.6% valid SQL |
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
pytest                                                    # 32 tests: attention vs SDPA, causal mask, BPE, init, overfit-one-batch, data
python scripts/build_data.py                              # shop.db + 200k queries (deterministic)
python scripts/train_tokenizer.py                         # BPE, vocab 2048
python scripts/train.py configs/pretrain/gpt2_sql.py      # any field overridable: --max_steps=500
python scripts/evaluate.py artifacts/runs/pretrain/gpt2_sql/checkpoints/best.pt --n 500   # + held-out completion
python scripts/plot_run.py artifacts/runs/pretrain/gpt2_sql
```

On a Kaggle GPU (token in `.kaggle/access_token`):

```bash
python kaggle/run.py --name gpt2-sql \
  "python scripts/build_data.py" "python scripts/train_tokenizer.py" \
  "python scripts/train.py configs/pretrain/gpt2_sql.py"
```

## Layout

```
src/nanosql/   tokenizer/ (BPE) · model/ (GPT) · data/ (DB, generator) · training/ · evaluation/
configs/       one file per experiment
scripts/       build_data · train_tokenizer · train · evaluate · generate · plot_run
notebooks/     interactive exploration of a trained model
kaggle/        run any pipeline on a Kaggle GPU
tests/
artifacts/     generated data, tokenizers, runs (gitignored)
```

