---
title: nanoSQL
emoji: 🗄️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
license: apache-2.0
short_description: Ask a SQLite database in plain English, get SQL
models: [ankitpokhrel/nanoSQL-Coder-1.5B-RL, Qwen/Qwen2.5-Coder-1.5B]
datasets: [ankitpokhrel/nanoSQL-data]
---

# nanoSQL

Ask a database a question in plain English and get back the SQL, run read-only, with the rows it returns.

Open one of three demo databases or upload your own SQLite file. The model is
[nanoSQL-Coder-1.5B-RL](https://huggingface.co/ankitpokhrel/nanoSQL-Coder-1.5B-RL) (Qwen2.5-Coder-1.5B + a LoRA trained
with reinforcement learning, about 69% right on databases it has never seen). Code and the full story:
[github.com/ankitpokhrel08/nanoSQL](https://github.com/ankitpokhrel08/nanoSQL).

This Space runs on a free CPU, so each answer takes a few seconds. Uploaded files stay on the Space's temporary disk;
don't upload anything private.
