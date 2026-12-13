---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B
library_name: peft
pipeline_tag: text-generation
language: [en]
datasets: [ankitpokhrel/nanoSQL-data, xlangai/spider]
tags: [text-to-sql, sql, lora, grpo, reinforcement-learning, spider]
---

# nanoSQL-Coder-1.5B-RL

Ask a database a question in plain English, get back SQL that runs. A LoRA adapter for
[Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B), the final model of
[nanoSQL](https://github.com/ankitpokhrel08/nanoSQL), a learning project that built a text-to-SQL model one paper at a
time. **Try it: [nanosql.streamlit.app](https://nanosql.streamlit.app/).**

![nanoSQL answering questions and refusing DROP / DELETE](https://huggingface.co/ankitpokhrel/nanoSQL-Coder-1.5B-RL/resolve/main/demo.gif)

[Watch as video (MP4)](https://huggingface.co/ankitpokhrel/nanoSQL-Coder-1.5B-RL/resolve/main/demo.mp4)

| | |
|---|---|
| base | Qwen2.5-Coder-1.5B: 1.54B parameters, Apache 2.0 |
| adapter | LoRA rank 16, alpha 32, on every attention and MLP projection: **18.5M trainable parameters** (1.2% of the base), 74 MB |
| step 1: fine-tune | next-token loss on the SQL only. Spider train (8,656 questions, 146 databases) + as many questions on a toy shop database |
| step 2: reinforcement learning | GRPO ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)), 300 steps: 8 samples per question, reward 1 if the query returns the same rows as the reference, KL penalty to step 1. Questions with an empty answer are left out (an empty query would score on them) |

## Results

Execution accuracy: a query is right only if it returns the same rows as the reference query. "Voting" writes 8 more
queries, runs them all and keeps the result most of them agree on.

| | Spider test (one / voting) | Spider dev (one / voting) | 100 hand-written shop questions (one / voting) |
|---|---|---|---|
| after step 1 | 64.6 / 69.6 | 64.1 / 67.1 | 90 / 92 |
| **this model** | **69.0 / 70.9** | **67.9 / 70.3** | 85 / 86 |

Spider test (2,147 questions, 40 databases) was used once, for these numbers only. By difficulty on Spider test (one
answer): one table 86%, grouping 76%, one join 62%, several joins or nesting 49%.

## Use

The prompt is the schema (tables, columns, foreign keys), then the question. The model writes SQLite-style SQL on one
line.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B", torch_dtype=torch.float32)
model = PeftModel.from_pretrained(model, "ankitpokhrel/nanoSQL-Coder-1.5B-RL").merge_and_unload().eval()

prompt = """### Schema
author(author_id, full_name, country)
book(book_id, title, author_id, published_year, genre, pages)
-- book.author_id = author.author_id

### Question
how many books were written by authors from Nigeria?
### SQL
"""
ids = tok(prompt, return_tensors="pt")
out = model.generate(**ids, max_new_tokens=128, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).split("\n")[0].strip())
```

The [nanoSQL repo](https://github.com/ankitpokhrel08/nanoSQL) has the full app: it reads the schema from SQLite,
Postgres or MySQL, runs every query read-only (writes are refused by the database itself), translates the SQL to the
database's dialect and can vote.

## 8-bit GGUF (llama.cpp)

`nanoSQL-Coder-1.5B-RL-Q8_0.gguf` is the same model with the LoRA merged in and the weights stored in 8 bits: 1.65 GB
instead of about 6 GB, no torch needed. The [live demo](https://nanosql.streamlit.app/) runs it.

| one answer | Spider dev | 100 shop questions | 22 simple |
|---|---|---|---|
| full model (adapter) | 67.9 | 85 | 95.5 |
| 8-bit GGUF | 67.6 | 84 | 95.5 |

```python
from llama_cpp import Llama  # pip install llama-cpp-python
llm = Llama.from_pretrained("ankitpokhrel/nanoSQL-Coder-1.5B-RL", "nanoSQL-Coder-1.5B-RL-Q8_0.gguf", n_ctx=8192)
out = llm.create_completion(prompt, max_tokens=128, temperature=0, stop=["\n"])  # prompt as above
print(out["choices"][0]["text"].strip())
```

## Limits

- About 7 in 10 questions right on a database it has never seen. Check the SQL before you rely on the answer.
- Trained on English questions and Spider-style schemas; long or messy schemas and nested queries are its weak spot.
- Treat its output as untrusted: run it read-only, as the app does.
