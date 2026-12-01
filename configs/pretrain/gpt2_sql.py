"""GPT-2-style ~12M model pretrained on synthetic SQL.

Goal: >= 90% of unconditionally generated queries execute on shop.db.
Run:  python scripts/train.py configs/pretrain/gpt2_sql.py       (or via kaggle/run.py)
"""

seed = 1337

# data (relative to artifacts/)
train_path = "data/sql_corpus/train.txt"
val_path = "data/sql_corpus/val.txt"
doc_format = "lines"  # one query per line, <|endoftext|> between them
tokenizer_path = "tokenizers/sql_2048.json"  # SQL corpus saturates at ~2086 merges with the GPT-2 regex

# model
n_layer = 6
n_head = 6
d_model = 384
block_size = 256
dropout = 0.1
prenorm = True

# optimisation
batch_size = 64
grad_accum = 1
lr = 6e-4
min_lr = 6e-5
weight_decay = 0.1
betas = (0.9, 0.95)
warmup_steps = 200
max_steps = 5000
grad_clip = 1.0

# eval / logging
eval_interval = 250
eval_iters = 50
sql_eval_interval = 500  # sample queries + execute them on shop.db
sql_eval_samples = 100
log_interval = 25
wandb = False
