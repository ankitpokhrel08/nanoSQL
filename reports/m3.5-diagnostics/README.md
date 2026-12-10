# M3.5: diagnose before spending GPU hours

**Status: done (2026-12-10).** Verdict: M3's bottleneck is English, not the M3 data. Phase 3 goes ahead as M4
(pretrain our own model on English + SQL).

M3 learned sentence *shapes*: 98% on familiar wording, 34% on unseen wording, 28% on Ankit's 100 questions. Two cheap
diagnostics check whether English pretraining can pay off before spending GPU hours on it. All M3 data, templates
and splits stayed frozen.

## Changes made for this phase
- **Human test v2:** Ankit's 100 graded questions (H1–H100, levels 1–4) replaced the 200-question v1 set (still in
  git at tag `m3`). Each has gold SQL; where several column lists are fine, alternative golds are separated by
  ` ;; ` and a match with any of them counts. H22, H46, H84, H94 have empty gold results.
- **22 simple questions** (`data/human_test/simple22.tsv`): a spot check only (±10 points of noise at n=22).
- **Grader** ([`nl2sql_eval.py`](../../src/nanosql/evaluation/nl2sql_eval.py)): `score_predictions` is shared by every
  model, accepts alternative golds and records which questions were right (for the per-tag split).

## Predictions (written before running)

Ankit asked Claude to make them; they were written before any model was scored on v2. The ceiling estimate is
**not blind** (Claude assigned the tags); the Qwen predictions are blind.

| question | predicted | actual |
|---|---|---|
| share of `wording` questions in the 100 (the ceiling) | ~45% *(not blind)* | 47% |
| best M3 model on the 100 | ~25% | 28% |
| Qwen few-shot on the 100 | ~30% | 34% |
| Qwen + LoRA on unseen wording | ~75% | **94.0%** |
| Qwen + LoRA on the 100 | ~45% | **66%** |

The two Qwen + LoRA predictions were far too low: pretraining helped more than expected, and it went past the
template ceiling.

## Step A: ceiling analysis of the 100 questions (no GPU)

Every question is tagged `wording` (an M3 template makes exactly this SQL; only the phrasing is new),
`missing_pattern` (the SQL needs a shape no template teaches, named), or `ambiguous` (the gold rests on a convention
the question doesn't fix). Tags: [`scripts/ceiling_tags.py`](../../scripts/ceiling_tags.py); per question:
[`ceiling.csv`](ceiling.csv) (Claude's tags, for Ankit to review).

| tag | n | best M3 correct |
|---|---|---|
| wording | 47 | 27 (57%) |
| missing_pattern | 52 | 0 |
| ambiguous | 1 | 1 (H94, only because its gold result is empty) |

**Ceiling: 47%**, the most a model can score if it understands English perfectly but knows only M3's SQL patterns.
The missing patterns are a long tail: the most common (about 4 questions each) are plain projections
(`SELECT * FROM t`), `IN (...)` / `!=` filters, joins that only list columns, filter + ORDER BY/LIMIT or a join
filter, date grouping, and `ORDER BY aggregate LIMIT 1` over a join.

## Step B: a pretrained model on the same task

Qwen2.5-0.5B (494M params, pretrained on English and code) via
[`pretrained/qwen.py`](../../src/nanosql/pretrained/qwen.py) and [`scripts/trackb.py`](../../scripts/trackb.py).
Same prompt content as M3 (schema + question → SQL, plain-text markers instead of special tokens), the same grader
and test samples.

- **few-shot:** 3 fixed M3 training examples (levels 1–3) in the prompt, no training.
- **LoRA:** r=16 on attention + MLP (8.8M trainable params, 1.75%), trained on exactly the M3 pairs with M3's budget
  (2000 steps × 128 examples), loss on the SQL only, fp16 on one T4 (~2 h).

### Results (execution accuracy, %)

| split | what it tests | M3 (SQL pretrain → fine-tune, s1337) | Qwen few-shot | Qwen + LoRA |
|---|---|---|---|---|
| val | familiar wording and shapes | 97.9 | 21.0 | **99.4** |
| test_phrasing | unseen wording | 33.6 | 28.3 | **94.0** |
| test_template | unseen query shapes | 60.1 | 18.9 | **83.3** |
| Ankit's 100 | real questions | 28.0 | 34.0 | **66.0** |
| 22 simple | spot check | 54.5 | 63.6 | **81.8** |
| valid SQL on the 100 | | 93 | 59 | 94 |

Across M3 seeds and variants (scratch, SQL pretrain, bigger), the 100 ranges from 24% to 30%.

**Ankit's 100 by difficulty level (%):**

| level | n | M3 | few-shot | LoRA |
|---|---|---|---|---|
| 1 | 35 | 31 | 37 | 80 |
| 2 | 23 | 35 | 70 | 65 |
| 3 | 26 | 23 | 8 | 54 |
| 4 | 16 | 19 | 19 | 56 |

**Ankit's 100 by Step A tag (questions correct):**

| tag | n | M3 | few-shot | LoRA |
|---|---|---|---|---|
| wording | 47 | 27 | 24 | **46** |
| missing_pattern | 52 | 0 | 10 | **19** |
| ambiguous | 1 | 1 | 0 | 1 |

## Findings
1. **M3's bottleneck is English, not the training data.** On the same 31.5k pairs, Qwen lifts unseen wording from
   34% to 94% and gets 46 of the 47 `wording` questions. The data was enough to teach the SQL; M3 couldn't map new
   phrasings onto it.
2. **Pretraining also beats the template ceiling.** 66% against a 47% ceiling: 19 correct answers need SQL no
   template teaches, which Qwen knew from pretraining. A model whose SQL comes only from the templates stays ≤ 47%.
3. **Few-shot alone isn't enough.** Without training: 21–34%, and 41% of its SQL on the 100 doesn't run. It does well
   on simple questions (64% on the 22) and breaks on joins and subqueries (8% at level 3).
4. **Unseen query shapes improve too** (60% → 83%): pretraining helps the model combine known pieces in new ways.
5. **The LoRA model memorised its training data** (loss 0.0000 by step 1000), and held-out scores stayed high.

## Limits
- One database (shop.db) for training and every test: nothing here says how a model handles another schema.
- Qwen is 45× bigger than M3 (494M vs 11M). These results don't separate pretraining from size: M4 does.
- The tags (and so the ceiling and the per-tag split) are Claude's, pending Ankit's review.
- 100 questions: one question = 1 point; level groups have 16–35 questions.
- Few-shot used 3 fixed examples; which examples go in the prompt was not tuned.

## Reproduce
```
python scripts/ceiling_tags.py                       # Step A -> ceiling.csv, ceiling_summary.json
python scripts/trackb.py fewshot                     # Step B few-shot (GPU)
python scripts/trackb.py lora                        # Step B LoRA: train + evaluate (GPU, ~2 h on a T4)
python scripts/trackb.py lora --eval-only --splits test_human test_simple
```
