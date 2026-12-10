# nanoSQL

A text-to-SQL language model built from scratch, one paper at a time.

Every paper becomes a module, a config flag or an experiment on the same codebase, each measured against the one
before. The database is the referee: a query counts as correct when it executes, and later, when it returns
the right rows.

## Milestones

| | milestone | papers | headline | report |
|---|---|---|---|---|
| M1 | GPT-2-style model from scratch | Transformer, GPT-1/2, BPE | **98.6%** valid SQL from an 11.5M model | [report](reports/m1-gpt-from-scratch/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/releases/tag/m1-gpt-from-scratch) |
| M1.5 | GPT-3 experiments | GPT-3, Chan 2022, Kaplan 2020 | ICL **13% → 99.6%** from bursty data alone; data floor at about 11.5M params | [report](reports/m1.5-gpt3-experiments/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m1.5-gpt3-experiments) |
| M2 | GPT-2 style → nanoLLaMA | Pre-LN, RMSNorm, SwiGLU, RoPE, GQA, KV cache | ties on loss; reaches the floor **~300 steps sooner**, ICL ~300 steps sooner, **3× smaller** KV cache | [report](reports/m2-nanollama/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m2) |
| M3 | First question → SQL | (template data, loss masking) | **97%** on template-like questions, **9%** on 176 hand-written ones | [report](reports/m3-question-to-sql/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m3) |

Planned next: scaling and training recipes → question + schema → SQL (Spider, BIRD) → fine-tuning → RL on
execution feedback.

## Setup

```bash
uv venv && uv pip install -e ".[dev]"     # extras: notebook, wandb
pytest                                    # 127 tests: model components vs references, KV cache, BPE, data, masking, M1 regression
```

Ask questions (M3): `python scripts/ask.py --ckpt <M3 checkpoint>`.

## Try the M1 model

```bash
python scripts/build_data.py --n 1000     # shop.db (generated queries need it to run)
mkdir -p artifacts/runs/pretrain/gpt2_sql/checkpoints artifacts/tokenizers
gh release download m1-gpt-from-scratch -p model.pt -O artifacts/runs/pretrain/gpt2_sql/checkpoints/best.pt
gh release download m1-gpt-from-scratch -p sql_2048.json -O artifacts/tokenizers/sql_2048.json

python scripts/generate.py                # interactive: type a prefix, get SQL + rows
python scripts/generate.py --prompt "SELECT c.city" -n 5
```

Or open [`notebooks/gpt2_sql.ipynb`](notebooks/gpt2_sql.ipynb) (`uv pip install -e ".[notebook]"`). It covers
completion, temperature, tokenization, next-token probabilities and in-context copying.

## How runs work

- **Configs** are plain Python files. Every field can be overridden from the command line:
  `python scripts/train.py configs/pretrain/gpt2_sql.py --max_steps=500`.
- **Run outputs** go to `artifacts/runs/<config path>/`: the resolved config, `log.jsonl`, checkpoints and samples.
  Each report lists the exact commands that produced its numbers.
- **GPU runs** use Kaggle. [`kaggle/run.py`](kaggle/run.py) bundles the code into a private kernel, runs the
  commands on a T4, and merges the remote `artifacts/` back into the local one. The token goes in
  `.kaggle/access_token`.

```bash
python kaggle/run.py --name gpt2-sql \
  "python scripts/build_data.py" "python scripts/train_tokenizer.py" \
  "python scripts/train.py configs/pretrain/gpt2_sql.py"
```

## Layout

```
src/nanosql/
  tokenizer/     byte-level BPE
  model/         one concept per file: config (flags + gpt2/llama presets), attention (MHA/GQA), mlp, swiglu,
                 rmsnorm, rope, kv_cache, block, gpt
  data/          shop.db, SQL generator, bursty documents, question -> SQL pairs (nl2sql)
  training/      pretraining loop
  evaluation/    execution-based validity, ICL probe, log-prob scoring, question -> SQL accuracy
  viz.py         shared plot style
configs/         pretrain/ · scaling/ · arch/ (M2) · nl2sql/ (M3)
scripts/         CLIs: build data, train, evaluate, generate, experiments, plots
reports/         one write-up per milestone, with its charts
data/human_test/ hand-written test questions (M3)
notebooks/       interactive exploration of a trained model
kaggle/          run any pipeline on a Kaggle GPU
tests/
artifacts/       generated data, tokenizers, runs, experiments (gitignored)
```
