# M3.5: diagnose before spending GPU hours

**Status: set up, not run.** Waiting for Ankit's predictions (below); nothing is run until they are written.

M3 learned sentence *shapes*: 98% on familiar wording, 35% on unseen wording, 9.4% on Ankit's 176 questions. A
bigger model and loss masking changed nothing, so the guess is that the model is data-limited and English is the
bottleneck. Before the 15–20 GPU-hour Phase 3 plan, two cheap diagnostics check whether English pretraining can pay
off. All M3 data, templates and splits stay frozen.

## Predictions (written before running)

Ankit asked Claude to make them. The test set changed mid-way: Ankit replaced his 200 v1 questions with 100 simpler,
graded ones (v2), so the predictions below are for v2 and were written before any model was scored on it. The
ceiling estimate is **not blind** (Claude assigned the tags); the Qwen predictions are blind.

| question | prediction (Claude) | reasoning |
|---|---|---|
| share of `wording` questions in the 100 (the ceiling) | ~45% *(not blind)* | v2 is much closer to the templates than v1 (19%) |
| best M3 model on the 100 | ~25% | about half the `wording` questions, as on v1 (52%), plus near zero elsewhere |
| Qwen few-shot on the 100 | ~30% | Qwen saw SQL in pretraining; simple single-table SQL should mostly work with 3 examples |
| Qwen + LoRA on unseen wording | ~75% | real English should carry a new phrasing to the right template |
| Qwen + LoRA on the 100 | ~45% | near the ceiling; LoRA on templates pulls it towards template SQL |

## Step A: ceiling analysis of test-human (no GPU)

Every scored question is tagged `wording` (an M3 template makes exactly this SQL; only the phrasing is new),
`missing_pattern` (the SQL needs a shape no template teaches, named), or `ambiguous` (the gold rests on a convention
the question doesn't fix). Tags are in [`scripts/ceiling_tags.py`](../../scripts/ceiling_tags.py), and the
per-question table is `ceiling.csv` (to be reviewed by Ankit before its numbers are used).

*(results pending)*

## Step B: pretrained-model control (Track B)

Qwen2.5-0.5B ([`pretrained/qwen.py`](../../src/nanosql/pretrained/qwen.py),
[`scripts/trackb.py`](../../scripts/trackb.py)) on the exact M3 task. It gets the same schema + question prompt
(plain-text markers instead of special tokens), the loss on the SQL only, the same example budget (2000 × 128),
fp16 on a T4, and the same grader and test samples.

- **few-shot:** 3 fixed M3 training examples (levels 1–3) in the prompt, no training.
- **LoRA:** r=16 on attention + MLP (8.8M trainable params, 1.75%), trained on the M3 pairs.

*(results pending)*

**How to read it.** If Qwen + LoRA is high on unseen wording and on `wording` questions, English is the
bottleneck: Phase 3 is worth it, and Qwen is the target to aim for. If it is low too, the M3 data (few templates
and phrasings) is the bottleneck, and Phase 3 needs rethinking first.
