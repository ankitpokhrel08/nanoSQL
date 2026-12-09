"""Shared settings for every M2 architecture ablation (scripts/ablate.py adds each arm's flags on top).

Same data, tokenizer and optimiser as M1 (configs/pretrain/gpt2_sql.py); shorter (loss plateaus by ~1.5k steps)
and with dense val-loss evals so "steps to floor" (first eval with val <= 0.62) is resolved to 100 steps.
"""

max_steps = 2000
eval_interval = 100
eval_iters = 50
sql_eval_interval = 0  # % valid SQL is measured once at the end (scripts/evaluate.py, 500 samples)
log_interval = 25
