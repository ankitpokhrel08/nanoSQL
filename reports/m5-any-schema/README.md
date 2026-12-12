# M5: any schema (Qwen2.5-0.5B + LoRA on Spider)

**Status: done (2026-12-12).** Plan: `docs/milestones/m5-any-schema.md` (local).

Up to M4 every model knew one database (the shop). M5 asks for SQL on a database the model has **never seen**, given
only its schema in the prompt. Base: Qwen2.5-0.5B + LoRA, the best light model from M3.5/M4.

## Setup

- **Data: Spider** (Yu et al. 2018, CC BY-SA 4.0; the HF `HAL-9001/spider-databases` zip, every SQLite file
  included). Train: 8,659 questions over 146 databases (3 gold queries fail in SQLite and were dropped). **Dev: 1,034
  questions over 20 databases that never appear in train** (all gold queries run). Dev is the main test.
- **Prompt:** same format as M3 (`### Schema / ### Question / ### SQL`). Schema = one `table(col, ...)` line per
  table, read from the SQLite file, **plus foreign keys** as `-- concert.stadium_id = stadium.stadium_id` lines
  (step 2 was folded in: keys always on). Prompt + answer: p50 147 tokens, p95 316, max 1,150.
- **Arms** (LoRA r=16 on attention + MLP, loss on SQL only, fp16 on a T4, ~3 passes over the arm's data, batch 128,
  peak lr 2e-4, 5% warmup, cosine; examples over 600 tokens dropped: 227 of them, they ran out of memory):
  - **A:** Spider train only (8,656 examples, 203 steps, 45 min)
  - **B:** Spider train + an equal-sized random sample of the M3 shop pairs (17,312 examples, 406 steps, 75 min)
  - C (B + Gretel) was not run: B already answers the main question.
- **Grading:** execution accuracy, the same grader as M3/M4 (rows compared as a multiset, order only when the gold
  has ORDER BY). Levels 1-4 are our `classify_level` buckets, not Spider's easy/medium/hard/extra.

## Results (execution accuracy, %)

| split | base Qwen (no training) | M3.5 shop LoRA | **A: Spider** | **B: Spider + shop** |
|---|---|---|---|---|
| **Spider dev** (20 unseen DBs) | 20.5 | 19.3 | 46.5 | **48.5** |
| valid SQL (Spider dev) | 47.7 | 49.0 | 68.9 | 72.3 |
| Spider dev L1 / L2 / L3 / L4 | 29 / 36 / 4 / 8 | 28 / 38 / 3 / 2 | 56 / 64 / 32 / 25 | 60 / 63 / 34 / 28 |
| **Ankit's 100** (shop schema) | 30 | 66 | 48 | **70** |
| 22 simple | 72.7 | 81.8 | 54.5 | **86.4** |

- **Spider training more than doubles unseen-database accuracy** (20 → 47-49%) and takes joins and nested queries
  (L3/L4) from ~5% to ~30%. Shop-only training (M3.5) does nothing for new databases (19%).
- **Mixing in shop pairs costs nothing on Spider** (B 48.5 vs A 46.5; one seed each, so treat the 2 points as a tie
  at best) and **keeps the shop skill**: A drops to 48% on the 100, B keeps 70% (M3.5's shop-only LoRA: 66%).
- **B is the M5 model.**
- Per database (B): from 24% (car_1, pets_1, world_1) to 79% (employee_hire_evaluation).

## Predictions vs outcome

| prediction (Claude, before running) | outcome |
|---|---|
| step 0: shop LoRA ~10-20% on Spider dev, base few-shot ~20-30% | 19.3%, 20.5% (zero-shot, cut at first newline) ✓ |
| A on Spider dev ~50-60% | 46.5% ✗ (slightly below) |
| B ≈ A on Spider dev, B keeps ~60%+ on the 100, A drops on the 100 | 48.5 ≈ 46.5; 70%; A 48% ✓ |
| hardest (nested / set ops) stays < 30% | L4: 25% (A), 28% (B) ✓ |

## Why it fails (pets_1, 24%, read by hand)

- **Invented column names:** the schema says `PetType`, the model writes `pet_type` (Spider's other databases use
  snake_case, so it "corrects" the name). Most of pets_1's misses are this one mistake.
- **Guessed values:** `WHERE pettype = "Dog"` when the data holds `'dog'`. The model never sees the data, only
  column names. Sample values in the schema should fix this (M6).
- **Invalid SQL:** 28% of B's Spider answers don't run (wrong table/column), the biggest single failure.

## Limits

- Spider dev is public and widely used: Qwen may have seen it in pretraining (can't rule out).
- Spider's databases are small and fairly clean; real ones have messier names and many more tables.
- One seed per arm. Results are on the 1,034 dev questions only, with our grader (Spider's official evaluator
  differs in details, so numbers aren't exactly comparable to the leaderboard).
