# M1: GPT-2-style model from scratch

**Result: 98.6% of unconditionally generated queries execute on `shop.db`** (target ≥ 90%).

Tag [`m1-gpt-from-scratch`](https://github.com/ankitpokhrel08/nanoSQL/releases/tag/m1-gpt-from-scratch) · Papers: Transformer (Vaswani 2017),
GPT-1 (Radford 2018), GPT-2 (Radford 2019), BPE (Sennrich 2015)

An 11.5M-parameter decoder-only Transformer and a byte-level BPE tokenizer, both written from scratch and trained
on 180k synthetic SQL queries for one toy database. The model is **unconditional**: it writes SQL with no question
as input. Its only job at this stage is to learn the language of SQL for one schema.

## What was built

| piece | file |
|---|---|
| byte-level BPE (GPT-2 regex pre-split, `<\|endoftext\|>`) | [`tokenizer/bpe.py`](../../src/nanosql/tokenizer/bpe.py) |
| GPT: causal attention, pre-norm blocks, tied embeddings, sampling | [`model/gpt.py`](../../src/nanosql/model/gpt.py) |
| toy shop database | [`data/shop_db.py`](../../src/nanosql/data/shop_db.py) |
| SQL generator, 4 difficulty levels, skeleton split | [`data/sql_generator.py`](../../src/nanosql/data/sql_generator.py) |
| training loop: AdamW, cosine schedule, mixed precision, checkpoints | [`training/pretrain.py`](../../src/nanosql/training/pretrain.py) |
| execution-based eval + held-out completion | [`evaluation/sql_validity.py`](../../src/nanosql/evaluation/sql_validity.py) |
| config | [`configs/pretrain/gpt2_sql.py`](../../configs/pretrain/gpt2_sql.py) |

## Results

500 samples from `<|endoftext|>` (temperature 1.0, top-k 50), each executed on `shop.db`:

| metric | value |
|---|---|
| valid SQL (executes) | **98.6%** |
| novel + valid (not in train set) | 84.0% |
| verbatim copies of train queries | 14.6% (below the 30% chance baseline, see [M1.5](../m1.5-gpt3-experiments/)) |
| unique | 100% |
| non-empty result (of valid) | 90.5% |
| level mix L1/L2/L3/L4 | 33 / 24 / 27 / 16% (corpus: 38 / 24 / 23 / 16%) |

![training](training.png)

One Kaggle T4, about 58 min, 5000 steps × 16k tokens:

| step | 0 | 500 | 1000 | 2000 | 3000 | 4000 | 5000 |
|---|---|---|---|---|---|---|---|
| val loss | 7.65 | – | 0.634 | 0.616 | 0.616 | 0.612 | 0.612 |
| valid SQL (100 samples) | 0% | 91% | 96% | 99% | 97% | 97% | 100% |

**Held-out completion.** The model gets the first half of 500 val queries, whose query shapes it never saw in
training, and writes the rest:

| | L1 | L2 | L3 | L4 | all |
|---|---|---|---|---|---|
| completion executes | 99.0% | 98.3% | 100% | 100% | **99.2%** |
| completion == original | 0% | 0% | 0% | 1.4% | 0.2% |

## Findings

- **SQL syntax is learned fast.** 91% valid at step 500. The remaining 4500 steps improve loss only slightly.
- **There is no overfitting after about 14 epochs** (train 0.604 / val 0.612). Train and val share no query
  *skeleton* (the query with its literals blanked out), so the low val loss reflects structure, not recall.
- **Initial loss is 7.65 ≈ ln(2048)**: the expected value for uniform predictions at init.
- **Exact match is about 0%, by construction.** `SELECT name FROM customers WHERE` has many valid continuations.
  Exact match only means something once a question pins the answer down (M4: Spider, BIRD).
- **Errors (7/500):**
  - 3 aliases that were never joined, e.g. `FROM order_items oi JOIN customers c ON o.customer_id = c.id` with no
    `orders o`. That is a schema-linking error already at 12M params.
  - The rest were empty value slots (`order_id = FROM`) and an unbalanced `)`.

## Tokenizer

Byte-level BPE, vocab 2048, **3.95 bytes/token** on SQL.

- **The corpus runs out of merges at about 2086.** The GPT-2 regex never merges across letter, digit and
  punctuation boundaries, and SQL has few distinct chunks, so vocab 4096 is unreachable.
- **40/47 probed pieces are single tokens**: ` FROM`, ` WHERE`, ` JOIN`, ` GROUP`, ` HAVING`, ` >=`, `(*)`,
  ` customers` …
- **`_` counts as punctuation**: `customer_id` → ` customer` `_` `id`.
- **Quotes never merge with the literal they enclose**: `'Kathmandu'` → ` '` `Kathmandu` `'`.
- **GPT-2's contraction rule splits literals**: `('shipped'` → `'s` `hipped`.

## Model

| | |
|---|---|
| layers / heads / d_model / context | 6 / 6 / 384 / 256 |
| params | 11.53M (`12·L·d² + V·d + T·d` + biases/LN, tied embeddings) |
| norm / MLP / positions | pre-norm LayerNorm + final LN / 4d GELU / learned |
| init | N(0, 0.02); residual projections N(0, 0.02/√(2L)) |
| optimiser | AdamW (0.9, 0.95), wd 0.1 on matrices, lr 6e-4 → 6e-5 cosine, 200 warmup, clip 1.0 |
| precision | fp16 + GradScaler (T4), bf16 on Ampere+, fp32 on mps/cpu |

## Data

`shop.db` is SQLite with customers (200), products (100), orders (1000) and order_items (3000), built with fixed
seeds. The generator samples templates at four levels and **executes every query**, keeping only those that run.
It then removes duplicates and splits train/val by skeleton hash, so val holds only unseen query shapes.

| level | pattern | share |
|---|---|---|
| 1 | single table, WHERE / ORDER BY / LIMIT | 38% |
| 2 | aggregates, GROUP BY / HAVING | 24% |
| 3 | two-table JOIN, LEFT JOIN anti-join | 23% |
| 4 | 3–4-table joins, scalar / IN / EXISTS subqueries | 16% |

200k unique queries · 116 chars on average · 179,894 train / 20,106 val.

## Reproduce

```bash
python scripts/build_data.py                              # shop.db + 200k queries (deterministic)
python scripts/train_tokenizer.py                         # BPE, vocab 2048
python scripts/train.py configs/pretrain/gpt2_sql.py      # ~1h on a T4
python scripts/evaluate.py artifacts/runs/pretrain/gpt2_sql/checkpoints/best.pt --n 500 --heldout 500
python scripts/plot_run.py artifacts/runs/pretrain/gpt2_sql
```
