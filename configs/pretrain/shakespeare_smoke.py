"""Smoke test for the training loop: tiny model on Tiny Shakespeare (~10 min on a laptop).

Checks that loss drops and samples look Shakespeare-ish before spending GPU time on SQL.
Run:  python scripts/build_data.py --shakespeare
      python scripts/train_tokenizer.py --input data/raw/shakespeare/train.txt --vocab-size 512 --name shakespeare_512
      python scripts/train.py configs/pretrain/shakespeare_smoke.py
"""

seed = 1337
train_path = "data/raw/shakespeare/train.txt"
val_path = "data/raw/shakespeare/val.txt"
doc_format = "text"  # one continuous stream
tokenizer_path = "tokenizers/shakespeare_512.json"

n_layer = 4
n_head = 4
d_model = 128
block_size = 128
dropout = 0.1
prenorm = True

batch_size = 32
grad_accum = 1
lr = 1e-3
min_lr = 1e-4
weight_decay = 0.1
betas = (0.9, 0.95)
warmup_steps = 100
max_steps = 2000
grad_clip = 1.0

eval_interval = 250
eval_iters = 20
sql_eval_interval = 0  # not SQL
sql_eval_samples = 0
log_interval = 50
wandb = False
