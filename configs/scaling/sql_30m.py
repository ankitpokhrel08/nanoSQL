"""Scaling study: 32.7M params. Same data, tokenizer and schedule as the other configs/scaling/ runs; only size changes.
Run: python scripts/train.py configs/scaling/sql_30m.py ; plot: python scripts/plot_scaling.py
"""

n_layer = 10
n_head = 8
d_model = 512

# identical for every size (the rest = TrainConfig / GPTConfig defaults, i.e. the M1 recipe)
max_steps = 2000  # 2000 x 16,384 tokens = 33M tokens (~5.6 epochs of the 5.9M-token corpus)
eval_interval = 100  # dense val-loss curve: one point per 1.6M tokens
eval_iters = 50
sql_eval_interval = 0  # loss only: sampling would dominate the cost of the small models
