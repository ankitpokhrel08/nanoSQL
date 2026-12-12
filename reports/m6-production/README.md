# M6: towards a local, production-grade app (in progress)

**Status: in progress (2026-12-12).** Plan: `docs/milestones/m6-production.md` (local).

Goal: as close to ~90% as possible on a database you pick, running locally, with safe execution. Same Spider setup
and grader as [M5](../m5-any-schema/) (execution accuracy; dev = 1,034 questions over 20 unseen databases).

## 1. Execution voting (M5 arm B, Qwen2.5-0.5B)

Greedy answer + 8 samples (T=0.7, top-p 0.95); run them all, keep the answer whose result rows most candidates share
(errors dropped, ties to the earliest). Oracle = any of the 9 is right.

| split | greedy | voting | oracle |
|---|---|---|---|
| Spider dev | 48.5 | **56.5** | 62.7 |
| valid SQL (Spider dev) | 72.3 | 88.7 | |
| Spider dev L1 / L2 / L3 / L4 | 60 / 63 / 34 / 28 | 67 / 67 / 50 / 33 | |
| Ankit's 100 | 70 | 72 | 74 |
| 22 simple | 86.4 | 90.9 | |

Voting mostly replaces SQL that doesn't run (valid 72 → 89%). Costs ~8x generation; ~4 s per question on a Mac.

## 2. Bigger code-tuned bases (arm-B recipe)

Same data and LoRA recipe as M5 arm B (405 steps), on Qwen2.5-Coder bases, gradient checkpointing, T4.
Greedy, no voting.

| split | 0.5B (M5 B) | **Coder-1.5B** | **Coder-3B** |
|---|---|---|---|
| Spider dev | 48.5 | 64.1 | **67.4** |
| valid SQL (Spider dev) | 72.3 | 89.5 | 90.2 |
| Spider dev L1 / L2 / L3 / L4 | 60 / 63 / 34 / 28 | 75 / 80 / 52 / 38 | 76 / 79 / 61 / 44 |
| pets_1 (M5's worst) | 24 | 38 | 55 |
| **Ankit's 100** | 70 | **90** | **90** |
| 22 simple | 86.4 | 95.5 | 86.4 |

- A code-pretrained base is the biggest single gain so far: **+16-19 points** on unseen databases, and the 100
  shop questions reach **90%** without voting.
- 3B over 1.5B: +3 on Spider dev, mostly on joins / nested queries (L3 +9, L4 +6); tie on the 100.
- Training time on one T4: ~3.5 h (1.5B), ~5.8 h (3B).

## Predictions vs outcome

| prediction (Claude, before running) | outcome |
|---|---|
| voting: +3-6 on Spider dev, oracle ~65-70% | +8.0, oracle 62.7% (gain ✓ beat it, oracle ✗ lower) |
| Coder-1.5B ~60-65%, Coder-3B ~65-72% on Spider dev | 64.1%, 67.4% ✓ |
| both ≥ 70% on the 100 | 90%, 90% ✓ |

## Next

- Example column values in the schema prompt (fixes 'Dog' vs 'dog'): 0.5B and Coder-1.5B running.
- Voting on the Coder models.
- A question set on one chosen database (the ~90% target).
