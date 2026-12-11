# M4: pretraining our own model on English (+ SQL)

**Status: done (2026-12-11).** Spec: `docs/milestones/m4-pretraining.md` (local).

M3.5 showed M3's bottleneck is English: Qwen2.5-0.5B + LoRA, on the same M3 data, lifted unseen wording from 34% to
94%. Open question: is Qwen better because it was *pretrained*, or because it is 45x bigger? M4 pretrains **our own**
27M nanoLLaMA on English, fine-tunes it on exactly the M3 pairs, and compares.

## Setup

| arm | pretraining (1B tokens) | then |
|---|---|---|
| P0 | none: M3 (11M, SQL-corpus pretrain, E1 finetune) | M3 pairs |
| **P1** | English only: FineWeb-Edu | M3 pairs, full fine-tune |
| **P2** | 85% FineWeb-Edu, 10% SQL text (our corpus + Gretel schemas/queries), 5% Gretel question → SQL | M3 pairs, full fine-tune |
| P3 | someone else's pretraining: SmolLM2-135M / 360M (~2T tokens) | M3 pairs, LoRA r=16 (as Qwen in M3.5) |

- **Model:** nanoLLaMA (RMSNorm, SwiGLU, RoPE, GQA), 8 layers × 512, 8 heads / 2 K/V heads, context 512, tied
  embeddings: **26.75M params, 22.55M without embeddings.**
- **Tokenizer v3:** our byte-level BPE, 8192 tokens, trained on 93 MB of English + SQL + M3 questions. English costs
  0.259 tokens/char (M3's tokenizer: 0.489). Trained with a new incremental trainer (same merges as the simple one,
  ~30x faster); encoded with HF `tokenizers` running our merges (identical ids on 10k held-out docs).
- **Data:** FineWeb-Edu sample-10BT files 000 + 001 (1.81B tokens; 1B read, so no English repeats); file 013 for the
  tokenizer sample and the validation shard. Every source was scanned for the 122 hand-written test questions: 25 of
  1.45M web documents and 461 Gretel rows were dropped; 90 SQL-corpus queries equal to a test answer or a
  test_template query were removed.
- **Pretraining:** AdamW (0.9, 0.95), wd 0.1, peak lr 6e-4, 2% warmup, cosine to 10%, 262k tokens/step × 3815 steps,
  fp16 + GradScaler, SDPA + `torch.compile` (74.7k tok/s on a T4, vs 33.9k for the old manual attention), one arm per
  T4: 4.1 h.
- **Fine-tuning (identical for P1/P2):** M3's 31.5k pairs, loss on the SQL only, 2000 steps × 128 examples, peak lr
  1e-4, 50 warmup steps, 2 seeds.

## Pretraining

| step (tokens) | P1 English val loss | P2 English val loss | P1 SQL val loss | P2 SQL val loss |
|---|---|---|---|---|
| 0 | 9.11 | 9.11 | 9.07 | 9.07 |
| 500 (131M) | 3.82 | 3.88 | 7.25 | 0.65 |
| 1000 (262M) | 3.47 | 3.51 | 6.31 | 0.63 |
| 2000 (524M) | 3.26 | 3.30 | 5.61 | 0.62 |
| 3815 (1.0B) | **3.13** | **3.18** | **5.20** | **0.60** |

English loss was still falling at the end (more tokens would help). P2 pays only 0.045 on English for reading 15%
less of it. P2's SQL val loss is in-distribution (our SQL corpus generator), so it overstates general SQL skill.

Greedy samples at the end (both: grammatical, repetitive, often wrong, as expected at 27M):

| prompt | P1 | P2 |
|---|---|---|
| The capital of France is | the capital of the French Empire. The capital of France is… | the capital of the United States… |
| To find the employee with the highest salary, you | need to know the employee's salary. | can find the following information: - What is the salary of the employee? |
| SELECT name FROM | SHOULD / The SHOULD OF SHOULD | `products WHERE price = (SELECT MIN(price) FROM products WHERE name LIKE '%Helmet%')` |

## Results (execution accuracy, %; mean of 2 seeds, seeds in brackets)

| split | M3 (11M) | **P1 English** (27M) | **P2 English + SQL** (27M) | SmolLM2-135M + LoRA | SmolLM2-360M + LoRA | Qwen-0.5B + LoRA |
|---|---|---|---|---|---|---|
| pretraining tokens | (SQL corpus) | 1B | 1B | ~2T | ~4T | ~18T |
| val (familiar) | 97.7 | 98.8 | 98.7 | 98.8 | 99.0 | 99.4 |
| test_phrasing (unseen wording) | 35.1 | **47.9** (45.0 / 50.8) | **66.6** (70.7 / 62.4) | 90.7 | 92.3 | 94.0 |
| test_template (unseen shape) | 61.0 | 64.9 | 66.1 | 73.7 | 80.9 | 83.3 |
| Ankit's 100 | 29.0 | **36.0** (34 / 38) | **40.5** (40 / 41) | 42.0 | 52.0 | 66.0 |
| 22 simple | 56.8 | 59.1 | 65.9 | 72.7 | 77.3 | 81.8 |
| valid SQL on the 100 | 92 | 87 | 91 | 83 | 85 | 94 |

P1/P2: mean of 2 seeds (seeds in brackets). SmolLM2 and Qwen: 1 run each, LoRA r=16 with the M3.5 recipe. Few-shot
without training (3 examples in the prompt): SmolLM2-135M 2% on the 100, SmolLM2-360M 15%, Qwen 34%; small base
models can't do the task from examples alone.

**Ankit's 100 by M3.5 tag** (questions correct, seed 1337 / 1338):

| tag | n | M3 | P1 | P2 | SmolLM2-135M | SmolLM2-360M | Qwen + LoRA |
|---|---|---|---|---|---|---|---|
| wording | 47 | 27 / 30 | 31 / 36 | 37 / 36 | 39 | 42 | 46 |
| missing_pattern | 52 | 0 / 0 | 3 / 2 | 2 / 5 | 3 | 10 | 19 |
| ambiguous | 1 | 1 / 0 | 0 / 0 | 1 / 0 | 0 | 0 | 1 |
| the 94 not in M3's training data | 94 | 22 / 24 | 28 / 32 | 34 / 35 | 36 | 46 | 60 |

Six of the 100 (H23, H31, H41, H58, H67, H88) appear word for word in M3's training questions; every model gets them
right, so the last row is the cleaner comparison.

## Predictions (Ankit's, before running) vs results

| prediction | result | |
|---|---|---|
| P1 unseen wording 33.6% → 55–75% | 47.9% | below the range, but +13 over M3 |
| P1 on the 100: 35–45%, ~0 on missing_pattern | 36%, 2–3 | ✅ |
| P2 on the 100: 40–50%, gaining on missing_pattern | 40.5%; gain mostly on **wording**, ~+1 on missing_pattern | score ✅, reason ❌ |
| P2 above the 47% template ceiling | 40.5% | ❌ |
| neither P1 nor P2 reaches Qwen + LoRA's 66% | 36 / 40.5 | ✅ |
| P3 (SmolLM2-135M) 50–60% | 135M: 42%; 360M: 52% | ❌ for 135M, ✅ for 360M |
| pretraining samples grammatical but often wrong | yes | ✅ |

## Findings
1. **Pretraining on English helps, with everything else equal.** P1 vs M3: +13 points on unseen wording, +7 on the
   100, +7 on the 94 unseen questions. P2 never got wrong a question M3 got right (12 wins, 0 losses on seed 1337).
2. **Adding SQL to pretraining helps more, but mostly on wording, not on new SQL shapes.** P2 reaches 67% on unseen
   wording, yet only 2–5 of the 52 missing_pattern questions. Its pretraining samples show it knew such shapes
   (subqueries, `MIN` in a subquery); fine-tuning on the shop templates seems to overwrite them. Likely why SQL helps
   wording: Gretel's question → SQL text teaches the *task* (map a question to a query), so the M3 pairs transfer
   better to new phrasings.
3. **Qwen is still far ahead.** P2 closes ~30% of the M3 → Qwen gap on the 100 (29 → 40.5 of 66) and ~53% on unseen
   wording. Our model read 1B tokens; Qwen ~18T, SmolLM2 ~2T.
4. **Pretraining vs size (P3).** At 135M, someone else's 2T-token pretraining nearly solves unseen *wording* (90.7%,
   close to Qwen's 94%) but adds little on the 100 over our P2 (42 vs 40.5): it gets 39 of the 47 wording questions
   but only 3 of the 52 missing_pattern ones. The missing patterns grow with size: 3 (135M), 10 (360M), 19 (Qwen).
   So *amount of pretraining* buys wording, and *size* (plus SQL seen in pretraining) buys new query shapes. Our
   27M P2 is ~2 points behind a 5x bigger model with 2000x more pretraining on the 100, but 24 points behind on
   unseen wording.
5. **Seed variance is large on unseen wording** (P2: 70.7 vs 62.4). With 2 seeds, gaps under ~5 points are noise.

## Examples from Ankit's 100 (P2 seed 1337)

**Wins (M3 wrong, P2 right):**

| id | question | M3 | P2 |
|---|---|---|---|
| H3 | Which products cost more than 5000? | `... WHERE price > 3600` | `SELECT name, price FROM products WHERE price > 5000` |
| H7 | Show employees earning more than 100000. | `... WHERE name LIKE 'Prakash %'` | `SELECT name, salary FROM employees WHERE salary > 100000` |
| H20 | What categories of products do we sell? | `SELECT * FROM employees WHERE name = 'Sagar Maharjan'` | `SELECT DISTINCT category FROM products` |
| H32 | How many customers do we have? | a 4-table join on 'books' | `SELECT COUNT(*) FROM customers` |
| H40 | What is the total salary paid to all employees? | `... WHERE salary BETWEEN 76000 AND 200000` | `SELECT SUM(salary) FROM employees` |
| H63 | Which employees work in the sales department? | `... strftime('%Y', hire_date) = 'sales'` | join on departments, `d.name = 'sales'` |
| H70 | Which customers have a cancelled order? | `... WHERE name = 'Shreya Khadka'` | join on orders, `o.status = 'cancelled'` |
| H72 | Which department has the most employees? | groups by city | join, `GROUP BY d.name ORDER BY COUNT(*) DESC LIMIT 1` |
| H90 | Which employees earn more than the average salary of their department? | `SELECT AVG(salary) FROM employees` | correlated subquery on `department_id` |
| H100 | Who is the customer that spent the most money overall? | `... WHERE name LIKE '% Thapa'` | 4-table join, `SUM(quantity * price)`, top 1 |

M3's failures are not near misses: on new wording it grabs a random template (a name filter, a date filter). P2's
answers have the right intent.

**Failures (P2 wrong):**

| id | question | gold | P2 |
|---|---|---|---|
| H5 | What are the names and cities of all customers? | `SELECT name, city FROM customers` | `SELECT name FROM customers` |
| H14 | Show customers who are not from Kathmandu. | `... city != 'Kathmandu'` | `... city = 'Kathmandu'` (negation lost) |
| H21 | Show employees whose name starts with A. | `... name LIKE 'A%'` | broken join with `'A.department_id ...` |
| H27 | Orders that are not cancelled. | `... status != 'cancelled'` | orders of a named customer |
| H36 | Show the 5 cheapest products. | `ORDER BY price ASC LIMIT 5` | `ORDER BY price DESC LIMIT 5` |
| H47 | Which cities have at least 30 customers? | `GROUP BY city HAVING COUNT(*) >= 30` | `IN (SELECT department_id ... salary > 30)` |
| H55 | How many different cities do our employees live in? | `COUNT(DISTINCT city)` | `COUNT(*) ... WHERE city = 'Lalitpur'` |
| H62 | List employees with their department name. | `SELECT e.name, d.name ... JOIN ...` | the join, plus an invented `WHERE d.name = 'sales'` |
| H71 | Total salary cost of each department, highest first. | `... GROUP BY d.name ORDER BY SUM(e.salary) DESC` | right, minus the `ORDER BY` |
| H93 | Which orders contain more than 3 different products? | `HAVING COUNT(DISTINCT product_id) > 3` | groups orders by status |

Most failures are shapes the templates never teach (`!=`, `LIKE 'A%'`, `COUNT(DISTINCT)`, a plain multi-column list),
or one missing/flipped piece (`ASC`, `ORDER BY`).

**A grader false positive:** H99 "Which cities have both customers and employees?" is scored correct for P2 with
`SELECT city FROM customers GROUP BY city HAVING COUNT(*) > 1`, which happens to return the same cities on shop.db.
Execution accuracy can't tell a lucky query from a right one.

## Limits
- One database (shop.db) for fine-tuning and every test: nothing here says how these models handle another schema.
  That is the next milestone.
- 1B pretraining tokens vs ~2T (SmolLM2) and ~18T (Qwen); our English loss was still falling.
- Gretel is LLM-generated; its question style may be closer to the test questions than real users'.
- 100 questions: 1 question = 1 point; 2 seeds per arm, and seeds differ by up to 8 points on unseen wording.
- SmolLM2 and Qwen were run once (one seed each); P1/P2 twice.
- P2's SQL mix repeats its data: ~5.4 passes over the SQL text, ~8.8 over Gretel question → SQL.

## Reproduce
```
python scripts/build_data.py && python scripts/build_nl2sql.py
python scripts/build_pretrain_text.py          # step 1: sources + leakage filters
python scripts/train_tokenizer_v3.py           # step 2: tokenizer v3 + equivalence check
python scripts/encode_pretrain.py              # step 3: token shards (Kaggle; ~50 min CPU)
python scripts/bench_pretrain.py configs/pretrain/m4_english.py          # step 4: throughput
python scripts/parallel.py "python scripts/train.py configs/pretrain/m4_english.py" \
                           "python scripts/train.py configs/pretrain/m4_mix.py"   # step 5: 4.1 h on 2 T4s
python scripts/ablate.py --suite nl2sql M4    # step 6-7: fine-tune 2 seeds + evaluate
python scripts/trackb.py lora --model HuggingFaceTB/SmolLM2-135M         # P3 (also fewshot, and -360M)
```
