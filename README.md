# nanoSQL

Ask a database a question in plain English and get back SQL that runs. Built from scratch, one paper at a time,
then pushed until it was good enough to use.

**Try it: [nanosql.streamlit.app](https://nanosql.streamlit.app/)** (three demo databases, or upload your own SQLite file)

![nanoSQL answering questions and refusing DROP / DELETE](assets/demo.gif)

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
on) adds a few points more. M7 trained the 1.5B with reinforcement learning (GRPO): it writes 8 queries per question
and is rewarded for the ones that return the right rows. On Spider's official test set (2,147 questions, never used
for any decision) one answer went from **64.6% to 69.0%**, and **70.9%** with voting. The price: the shop questions
dropped from 90% to 85%. Read the numbers honestly: about **69% on a database the model has never seen**. A local app
answers questions over SQLite, Postgres or MySQL, and the database itself refuses anything but reading.

## The model

**nanoSQL-Coder-1.5B-RL** = [Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) (1.54B parameters,
Apache 2.0) + a LoRA adapter (rank 16 on every attention and MLP projection: **18.5M trainable parameters**, 1.2% of
the base, 74 MB).

| step | what | data |
|---|---|---|
| 1. fine-tune | LoRA, next-token loss on the SQL only | Spider train (8,656 questions, 146 databases) + as many shop questions; schema with keys in the prompt |
| 2. reinforcement learning | GRPO, 300 steps: 8 samples per question, reward = same rows as the reference, KL to step 1 | Spider train questions whose answer is not empty |

| | Spider test (one / voting) | Spider dev (one / voting) | User's 100 (one / voting) |
|---|---|---|---|
| untrained base | 54.8 / – | 58.0 / – | 66 / – |
| after step 1 | 64.6 / 69.6 | 64.1 / 67.1 | 90 / 92 |
| **after step 2 (released)** | **69.0 / 70.9** | **67.9 / 70.3** | 85 / 86 |

The untrained base knows a lot of SQL but doesn't answer the way an app needs: it spreads the query over several
lines and often keeps writing after it. Read like the app reads answers (the first line), it scores **9.5%** on Spider
test; with a lenient reader that joins the lines (`anyschema.py eval --multiline`), 54.8%. Fine-tuning teaches it to
answer with exactly one runnable query, as well as the task itself.

On Hugging Face: [model](https://huggingface.co/ankitpokhrel/nanoSQL-Coder-1.5B-RL) ·
[data](https://huggingface.co/datasets/ankitpokhrel/nanoSQL-data). Or download it from the [m7 release](https://github.com/ankitpokhrel08/nanoSQL/releases/tag/m7) (the base model downloads
from Hugging Face on first use):

```bash
mkdir -p artifacts/runs/anyschema/coder15_rl/adapter
gh release download m7 -R ankitpokhrel08/nanoSQL -D artifacts/runs/anyschema/coder15_rl/adapter
```

## How it is tested

The database is the referee. A query is correct only if it **returns the same rows as the reference query**, not if it
looks similar.

| test | what it measures |
|---|---|
| **Spider dev** | 1,034 questions over 20 databases kept out of training: does it generalise to a new schema? |
| **User's 100** | 100 hand-written questions on the shop database, levels 1-4, with a reference answer each (plus 22 simple ones) |
| **Safety suite** | DROP / DELETE / UPDATE / `SELECT INTO` / lock / sleep attacks against SQLite and a throw-away Postgres server, first through the app and then straight at the engine with the guard skipped |
| **Unit tests** | 280 in total: tokenizer, model, data, grader, voting, GRPO, database backends |

Every report states its predictions before the run and compares them with the outcome afterwards.

## Milestones

| | milestone | headline | report |
|---|---|---|---|
| M1 | GPT-2-style model from scratch | **98.6%** valid SQL from an 11.5M model | [report](reports/m1-gpt-from-scratch/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m1-gpt-from-scratch) |
| M1.5 | GPT-3 experiments | in-context learning **13% → 99.6%** from bursty data alone | [report](reports/m1.5-gpt3-experiments/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m1.5-gpt3-experiments) |
| M2 | GPT-2 → nanoLLaMA | RMSNorm, SwiGLU, RoPE, GQA: same loss **~300 steps sooner**, **3× smaller** KV cache | [report](reports/m2-nanollama/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m2) |
| M3 | First question → SQL | **97%** on template wording, **28%** on hand-written questions | [report](reports/m3-question-to-sql/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m3) |
| M3.5 | Diagnostics | Qwen 0.5B + LoRA on the same data: **66%**. The bottleneck is English | [report](reports/m3.5-diagnostics/) |
| M4 | Pretrain our own 27M on English | 1B tokens: hand-written **28% → 40.5%** | [report](reports/m4-pretraining/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m4) |
| M5 | Any schema (Spider) | unseen databases **20% → 48.5%** | [report](reports/m5-any-schema/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m5) |
| M6 | Production | Coder 1.5B / 3B: unseen **64% / 67%**, hand-written **90%**; voting; safe local app | [report](reports/m6-production/) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m6) |
| M7 | Reinforcement learning | GRPO, reward = right rows: Spider test **64.6% → 69.0%** (70.9% with voting) | [model](https://github.com/ankitpokhrel08/nanoSQL/releases/tag/m7) · [tag](https://github.com/ankitpokhrel08/nanoSQL/tree/m7) |

## Ask your own database

```bash
uv pip install -e ".[trackb,app]"
streamlit run src/nanosql/app/web.py        # upload a SQLite file or paste a Postgres / MySQL URL
python scripts/askdb.py --db my.sqlite      # same thing in the terminal
```

The app runs locally on CPU or an Apple GPU (nanoSQL-Coder-1.5B-RL: about 3 s a question on a laptop; download it first, see [The model](#the-model)). Every
answer shows the exact query
that ran, translated to your database's dialect by sqlglot, with a Copy button.

**Public demo: [nanosql.streamlit.app](https://nanosql.streamlit.app/).** [`deploy/streamlit/`](deploy/streamlit/) runs the same app on Streamlit Community Cloud (free, 2.7 GB):
three demo databases plus SQLite upload, no connection URLs, and the model as an 8-bit GGUF run by llama.cpp (1.65 GB,
no torch). 8-bit costs almost nothing: Spider dev 67.9 → 67.6, User's 100 85 → 84.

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
