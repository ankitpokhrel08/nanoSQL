# M1.5: What GPT-3 taught me, on a 12M model

**Result: in-context copying appears from data structure alone, going from 13% to 99.6% at K = 1. The scaling
study hits the data's floor at about 11.5M params.**

Tag [`m1.5-gpt3-experiments`](https://github.com/ankitpokhrel08/nanoSQL/tree/m1.5-gpt3-experiments) · Papers: GPT-3
(Brown 2020), Chan et al. 2022 (bursty data → ICL), Kaplan et al. 2020 (scaling laws)

GPT-3 adds no architecture, only scale, in-context learning and evaluation tricks. So this milestone is a set of
experiments on the [M1](../m1-gpt-from-scratch/) model, plus the tooling to run them.

| # | question | answer |
|---|---|---|
| 0 | Is M1's 14.6% verbatim-copy rate memorisation? | No. Fresh generator draws hit the train set 30.3% of the time; the model 12.2%. |
| 1 | Does M1 learn from examples in its prompt? | No. Flat at the ≈ 1/8 prior for K = 0…8. |
| 2 | Can data structure alone make it do so? | Yes. Bursty documents → 99.6% copying at K = 1, but only *within a document*. |
| 3 | Does loss follow a power law in size? | The shape fits, but the 0.607 floor arrives at about 11.5M; 32.7M is no better. |
| 4 | Does the model's own log p pick valid SQL? | Somewhat: 92 → 96% valid on a weak model, nothing to fix on a strong one. |

## What was built

| piece | file |
|---|---|
| bursty corpus: 3–5 related queries per document | [`data/bursty.py`](../../src/nanosql/data/bursty.py), [`scripts/build_bursty.py`](../../scripts/build_bursty.py) |
| multi-query documents in training (`doc_format="docs"`), step snapshots (`checkpoint_steps`) | [`training/pretrain.py`](../../src/nanosql/training/pretrain.py) |
| ICL K-sweep probe | [`evaluation/icl.py`](../../src/nanosql/evaluation/icl.py), [`scripts/icl_sweep.py`](../../scripts/icl_sweep.py) |
| log-prob scorer + reranking test | [`evaluation/scoring.py`](../../src/nanosql/evaluation/scoring.py), [`scripts/rerank.py`](../../scripts/rerank.py) |
| generator copy-rate baseline, invalid-by-level metric | [`scripts/copy_baseline.py`](../../scripts/copy_baseline.py), [`evaluation/sql_validity.py`](../../src/nanosql/evaluation/sql_validity.py) |
| scaling configs + plot / fit | [`configs/scaling/`](../../configs/scaling/), [`scripts/plot_scaling.py`](../../scripts/plot_scaling.py) |

## 0. Memorisation needs a baseline

I re-ran M1 (same config and seed) with 500 samples per eval point instead of 100. Final val loss is 0.610, and
98.8% of samples are valid.

![novelty](novelty.png)

| | value |
|---|---|
| fresh *generator* queries already in train.txt (1000 draws) | **30.3%** (L1 22 / L2 40 / L3 33 / L4 27%) |
| model samples verbatim in train.txt (500, final) | **12.2%** (9–13% at every eval point after step 500) |
| novel + valid | 78% at step 500 → 85–89% from step 1000 |
| non-empty result (of valid) | 90.7% |
| invalid, by level | L1 3/166 · L2 1/113 · L3 2/143 · L4 **0/78** |

- **The model copies train queries less often than its own data source does.** Short queries have few possible
  values, so a perfect sampler of the generator would land on a train query 30% of the time. The likely cause is
  that the model's distribution is slightly flatter than the generator's on the most common queries (not tested).
- **Errors are local slips, not failures to compose.** L4 (multi-join, subqueries) had zero errors. The failures
  were an alias that was never joined, a value slot left empty, and an unbalanced `)`.

## 1. In-context learning K-sweep (mini Fig 1.2)

**Setup.**
- **Prompt:** K copies of `SELECT name FROM customers WHERE city = '<c>'`, then the open prefix `... city =`.
- **Metric:** the share of 200 samples that pick the context city, averaged over all 8 cities. With K = 0 this is
  the model's prior, ≈ 1/8. Only the open query is executed.
- **Separators:** examples are joined either by `<|endoftext|>`, like training documents, or by a newline, like
  queries inside a bursty document.

![icl](icl.png)

| | K=0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| M1 step 500, `<eot>` | 11.9% | 12.1 | 13.9 | 11.8 | 12.9 |
| M1 final, `<eot>` | 11.5% | 11.3 | 10.5 | 9.8 | 10.5 |
| M1 final, newline | 11.5% | 10.8 | 9.6 | 9.4 | 7.9 |

M1 ignores its context. Every training document is a single query, so text before an `<|endoftext|>` never
helps predict text after it. The model learned to treat `<|endoftext|>` as a hard reset.

## 2. Bursty data makes in-context copying appear

**New corpus.** 30% of documents are bursty: 3–5 newline-separated queries in one document. Half of them use one
city throughout, the other half one table. The rest is the M1 corpus. Same 12M config and tokenizer, 1500 steps.

| | K=0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| bursty, `<eot>` | 12.6% | 12.2 | 14.1 | 12.2 | 14.8 |
| **bursty, newline** | 12.6% | **99.6** | **99.6** | **99.8** | **99.4** |
| bursty at step 500, newline | 11.4% | 15.7 | 13.4 | 13.4 | 12.9 |

- **ICL appears from data structure alone** (Chan et al. 2022). The same architecture goes from ignoring its
  context to copying it once related tokens co-occur in one document. Completions stay 99% valid, and
  unconditional generation is unaffected (97% valid vs 98% for M1 at step 1500).
- **The model learned "copy within a document", not "copy from the prompt".** With `<|endoftext|>` between the
  same examples, the effect disappears. This is why GPT-3's few-shot prompts are written as one document.
- **Copying appears suddenly.** There is none at step 500, and it is saturated by step 1500, which is consistent
  with the induction-head phase change (Olsson 2022). I did not pin down the exact step.
- **One example is enough.** The curve is a step at K = 1, not GPT-3's gradual rise, because copying a city is a
  much easier task.

## 3. Mini scaling study (mini Fig 3.1)

Four sizes with the same data, tokenizer and recipe: 2000 steps (33M tokens, about 5.6 epochs). Compute is
C = 6·N·D.

![scaling](scaling.png)

| params | 0.9M | 3.0M | 11.5M | 32.7M |
|---|---|---|---|---|
| layers / d_model | 3 / 128 | 3 / 256 | 6 / 384 | 10 / 512 |
| best val loss | 0.635 | 0.618 | **0.609** | 0.610 |
| above the fitted floor | 0.028 | 0.011 | 0.002 | 0.003 |
| T4 time (incl. evals) | 2.3 min | 2.7 min | 7.7 min | 17.6 min |

- **The fit is L(N) = 0.607 + A·N^−0.71.** The shape is a power law, with excess loss falling 2.6× from 0.9M to
  3M. But that rests on 4 points, and the last two are within eval noise of each other.
- **The floor of about 0.607 nats/token is the generator's randomness**: which literal, which column, which
  `LIMIT`. 32.7M is no better and slightly overfit (train 0.608 / val 0.613). Once the data has nothing more to
  give, more parameters don't help, which is why GPT-3 / Kaplan scale data with parameters.
- **The compute-efficient frontier is made of small models.** At each budget, the best loss comes from the
  smallest model that has not yet plateaued: 0.9M up to about 1.5·10¹⁴ FLOPs, then 3M, then 11.5M. 32.7M is never
  on the frontier.

## 4. Log-probability reranking (GPT-3's multiple-choice trick)

`score(prompt, completion)` returns the sum and the per-token mean of log p, including the final
`<|endoftext|>`, so a query that stops too early is penalised. The test uses 200 held-out val prefixes (the first
half of each query), samples 5 completions each, and measures how often the chosen completion executes:

| | M1 final | M1 step 500 |
|---|---|---|
| random pick (expected) | 99.4% | 92.1% |
| top by mean log p | 99.5% | 94.5% |
| **top by sum log p** | **100%** | **96.0%** |
| bottom by mean log p | 98.0% | 86.5% |
| at least one of 5 executes | 100% | 100% |
| prompts with mixed valid/invalid candidates | 6 | 59 (random 73% → top-mean 81%) |

- **Reranking helps only when there is something to fix.** On M1 final, only 6/200 prompts had a mix of valid and
  invalid candidates. On the step-500 model, the sum closes half of the gap between a random pick and the best of
  5 (92 → 96).
- **Sum beats the length-normalised mean here.** The sum favours shorter completions, which have fewer places to
  go wrong. Both scores separate valid from invalid completions only weakly: mean log p is −0.81 for valid and
  −0.89 for invalid.

## Reproduce

Everything ran on two Kaggle T4 kernels, about 45 min each. Outputs go to `artifacts/experiments/`.

```bash
R=artifacts/runs/pretrain
python scripts/train.py configs/pretrain/gpt2_sql.py --run_name=pretrain/gpt2_sql_eval500 \
  --sql_eval_samples=500 --checkpoint_steps="(500,)"                                 # 0: dense novelty curve
python scripts/evaluate.py $R/gpt2_sql_eval500/checkpoints/best.pt --n 500 --heldout 0
python scripts/copy_baseline.py --n 1000
python scripts/build_bursty.py && python scripts/train.py configs/pretrain/bursty_sql.py   # 2
python scripts/icl_sweep.py --plot --ckpt \
  m1_step500=$R/gpt2_sql_eval500/checkpoints/step_000500.pt m1_final=$R/gpt2_sql_eval500/checkpoints/best.pt \
  bursty_step500=$R/bursty_sql/checkpoints/step_000500.pt bursty_final=$R/bursty_sql/checkpoints/best.pt   # 1, 2
for s in 1m 3m 12m 30m; do python scripts/train.py configs/scaling/sql_$s.py; done
python scripts/plot_scaling.py                                                             # 3
python scripts/rerank.py $R/gpt2_sql_eval500/checkpoints/best.pt --label m1_final         # 4
python scripts/rerank.py $R/gpt2_sql_eval500/checkpoints/step_000500.pt --label m1_step500
```
