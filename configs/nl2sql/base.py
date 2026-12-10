"""M3: schema + question -> SQL. nanoLLaMA (M2 preset) trained on (question, SQL) examples, loss on the SQL only.

Examples are at most 168 tokens with the nl2sql_4096 tokenizer (scripts/build_nl2sql.py prints the lengths), so
block_size 256 is enough; RoPE has no position table, so a longer context later costs nothing to add.
"""

tokenizer_path = "tokenizers/nl2sql_4096.json"
train_path = "data/nl2sql/train.jsonl"
val_path = "data/nl2sql/val.jsonl"
doc_format = "nl2sql"
mask_prompt = True

# nanoLLaMA (M2): RMSNorm + SwiGLU + RoPE + GQA, no biases
use_rmsnorm = True
use_swiglu = True
d_ff = 1024
use_rope = True
n_kv_head = 2
bias = False
block_size = 256

batch_size = 128  # whole examples (~115 tokens): ~15k tokens per step, like M1/M2
# 31.5k training pairs (43k unique clean questions in all: the frozen templates can't produce more), so 2000 steps
# is ~8 passes; best.pt is the checkpoint with the lowest val loss, which guards against overfitting
max_steps = 2000
eval_interval = 200
eval_iters = 20
sql_eval_interval = 0  # question -> SQL accuracy is measured after training (scripts/eval_nl2sql.py)
log_interval = 25
