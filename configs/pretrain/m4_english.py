"""M4 P1: our ~27M nanoLLaMA pretrained on English only (FineWeb-Edu), then fine-tuned on the M3 pairs.

Run:  python scripts/train.py configs/pretrain/m4_english.py     (Kaggle; shards from scripts/encode_pretrain.py)
P2 (configs/pretrain/m4_mix.py) changes only train_mix.
"""

seed = 1337
tokenizer_path = "tokenizers/v3_8192.json"
doc_format = "shards"
train_mix = {"fineweb_000.bin+fineweb_001.bin": 1.0}
val_shards = {"val": "fineweb_val.bin",            # held-out English (FineWeb-Edu file 013)
              "val_sql": "data/sql_corpus/val.txt"}  # held-out SQL (our schema): what does English-only know?

# model: nanoLLaMA (M2) scaled up
use_rmsnorm = True
use_swiglu = True
use_rope = True
bias = False
n_layer = 8
n_head = 8
n_kv_head = 2
d_model = 512
d_ff = 1408  # ~2/3 * 4 * 512
block_size = 512
dropout = 0.0  # one pass over fresh text: nothing to overfit
use_sdpa = True
compile = True  # benchmark: SDPA + torch.compile 74.7k tok/s vs 33.9k for manual attention

# optimisation: 32 x 16 x 512 = 262k tokens per step
batch_size = 32
grad_accum = 16
lr = 6e-4
min_lr = 6e-5  # cosine to 10%
weight_decay = 0.1
betas = (0.9, 0.95)
grad_clip = 1.0
max_steps = 3815  # x 262k = 1.0B tokens (Ankit, after the benchmark: 74.7k tok/s -> ~3.7 h on one T4)
warmup_steps = 76  # 2%

eval_interval = 100
eval_iters = 20
sql_eval_interval = 0
log_interval = 10
checkpoint_minutes = 30
session_hours = 11  # Kaggle stops at 12 h: save and pause before that
resume = True
sample_every = 381  # ~10% of training
sample_prompts = ("The capital of France is", "The average of 4 and 6 is",
                  "To find the employee with the highest salary, you", "SELECT name FROM")
