# nanoSQL

Ask a database a question in plain English and get back SQL that runs. Built from scratch, one paper at a time,
then pushed until it was good enough to use.

![Execution accuracy by milestone](reports/progress.png)

## The story

nanoSQL started with nothing pretrained. A byte-level BPE tokenizer and an 11.5M GPT-2-style model, both written from
scratch, learned to write SQL for one toy shop database: **98.6%** of the queries it generated executed (M1). The
same codebase then grew GPT-3-style in-context learning (M1.5) and a LLaMA-style architecture (M2). In M3 the model
finally got a question as input. It scored **97%** on questions worded like its training templates, but only **28%**
on 100 questions written by hand. It had learned which sentence shape maps to which query, not what the words meant.

So the next step was finding the bottleneck before spending GPU hours. Qwen2.5-0.5B, fine-tuned with LoRA on exactly
the same data, reached **66%** on the hand-written 100, so the missing piece was English (M3.5). Pretraining our own
27M model on 1B tokens of English moved it from 28% to **40.5%** (M4): real progress, but the rest of the gap is
scale that a learning project can't afford. From there the project builds on pretrained models. Training on Spider
(146 databases, each question with its own schema) taught the model to read *any* schema: on 20 databases it has
never seen, accuracy went from **20% to 48.5%** (M5).

M6 made it useful. Code-pretrained Qwen2.5-Coder models lifted unseen databases to **64% (1.5B) and 67% (3B)** and
the hand-written shop questions to **90%**. Execution voting (write 9 queries, keep the result most of them agree
on) adds about 8 points. A local app answers questions over SQLite, Postgres or MySQL, and the database itself refuses
anything but reading. Read the numbers honestly: about **65% on a database the model has never seen**, and about
**90% on a database it has training questions for**. Still running: example column values in the prompt, and
reinforcement learning (GRPO) that rewards queries returning the right rows (M7).

## How it is tested

The database is the referee. A query is correct only if it **returns the same rows as the reference query**, not if it
looks similar.

| test | what it measures |
|---|---|
| **Spider dev** | 1,034 questions over 20 databases kept out of training: does it generalise to a new schema? |
| **Ankit's 100** | 100 hand-written questions on the shop database, levels 1-4, with a reference answer each (plus 22 simple ones) |
| **Safety suite** | DROP / DELETE / UPDATE / `SELECT INTO` / lock / sleep attacks against SQLite and a throw-away Postgres server, first through the app and then straight at the engine with the guard skipped |
| **Unit tests** | 280 in total: tokenizer, model, data, grader, voting, GRPO, database backends |

Every report states its predictions before the run and compares them with the outcome afterwards.

## Milestones

| | milestone | headline | report |
|---|---|---|---|
| M1 | GPT-2-style model from scratch | **98.6%** valid SQL from an 11.5M model | [report](reports/m1-gpt-from-scratch/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/releases/tag/m1-gpt-from-scratch) |
| M1.5 | GPT-3 experiments | in-context learning **13% → 99.6%** from bursty data alone | [report](reports/m1.5-gpt3-experiments/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m1.5-gpt3-experiments) |
| M2 | GPT-2 → nanoLLaMA | RMSNorm, SwiGLU, RoPE, GQA: same loss **~300 steps sooner**, **3× smaller** KV cache | [report](reports/m2-nanollama/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m2) |
| M3 | First question → SQL | **97%** on template wording, **28%** on hand-written questions | [report](reports/m3-question-to-sql/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m3) |
| M3.5 | Diagnostics | Qwen 0.5B + LoRA on the same data: **66%**. The bottleneck is English | [report](reports/m3.5-diagnostics/) |
| M4 | Pretrain our own 27M on English | 1B tokens: hand-written **28% → 40.5%** | [report](reports/m4-pretraining/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m4) |
| M5 | Any schema (Spider) | unseen databases **20% → 48.5%** | [report](reports/m5-any-schema/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m5) |
| M6 | Production | Coder 1.5B / 3B: unseen **64% / 67%**, hand-written **90%**; voting; safe local app | [report](reports/m6-production/) |
| M7 | Reinforcement learning | GRPO with an execution reward. *Running* | |

## Ask your own database

```bash
uv pip install -e ".[trackb,app]"
streamlit run src/nanosql/app/web.py        # upload a SQLite file or paste a Postgres / MySQL URL
python scripts/askdb.py --db my.sqlite      # same thing in the terminal
```

The app runs locally on CPU or an Apple GPU (Qwen2.5-Coder-1.5B + our LoRA: about 3 s a question on a laptop). Pick
up to three models in the sidebar to compare their SQL and results side by side. Every answer shows the exact query
that ran, translated to your database's dialect by sqlglot, with a Copy button.

Model output is treated as untrusted, so writes are blocked by the database, not by the prompt: a read-only file or
`READ ONLY` transaction, a guard that allows exactly one SELECT (no `INTO`, `FOR UPDATE`, DML inside CTEs, file or
sleep functions), a timeout, a row cap and a rollback after every query. Use a SELECT-only database user anyway; the
app warns if yours can write.

## Setup

```bash
uv venv && uv pip install -e ".[dev]"     # extras: notebook, wandb, trackb (Qwen + LoRA), app
pytest                                    # Postgres tests start a throw-away server if initdb is installed
```

Training runs on Kaggle GPUs. [`kaggle/run.py`](kaggle/run.py) bundles the code into a private kernel, runs the given
commands on a T4 and merges the remote `artifacts/` back into the local one. Configs are plain Python files and every
field can be overridden from the command line. Each report lists the exact commands behind its numbers.

```bash
python kaggle/run.py --name coder15 \
  "python scripts/anyschema.py train --arm B --keys --model Qwen/Qwen2.5-Coder-1.5B --grad-ckpt --name coder15_B"
```

To try the from-scratch M1 model (attached to its release):

```bash
python scripts/build_data.py --n 1000     # shop.db: generated queries need it to run
mkdir -p artifacts/runs/pretrain/gpt2_sql/checkpoints artifacts/tokenizers
gh release download m1-gpt-from-scratch -p model.pt -O artifacts/runs/pretrain/gpt2_sql/checkpoints/best.pt
gh release download m1-gpt-from-scratch -p sql_2048.json -O artifacts/tokenizers/sql_2048.json
python scripts/generate.py                # type a prefix, get SQL + its rows
```

## Layout

```
src/nanosql/
  tokenizer/     byte-level BPE
  model/         one concept per file: attention (MHA/GQA), mlp, swiglu, rmsnorm, rope, kv_cache, block, gpt
  data/          shop.db, SQL generator, question -> SQL pairs, pretraining text, Spider
  training/      pretraining loop
  evaluation/    execution grading, ICL probe, voting
  pretrained/    Qwen + LoRA fine-tuning, GRPO
  app/           safe database backends (SQLite / Postgres / MySQL), engine, Streamlit UI
configs/         pretrain/ · scaling/ · arch/ · nl2sql/
scripts/         build data, train, evaluate, ask, plots
reports/         one write-up per milestone, with charts
data/human_test/ hand-written test questions
kaggle/          run any pipeline on a Kaggle GPU
tests/
```
