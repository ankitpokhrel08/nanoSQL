"""nanoLLaMA on the M1 SQL corpus: RMSNorm + SwiGLU + RoPE + GQA, no biases. Same data, tokenizer, size and recipe
as configs/pretrain/gpt2_sql.py; only the architecture flags differ (see src/nanosql/model/config.py: llama()).
"""

use_rmsnorm = True
use_swiglu = True
d_ff = 1024  # 2/3 * 4 * 384: SwiGLU's 3 matrices hold the same weights as GELU's 2
use_rope = True
n_kv_head = 2
bias = False

max_steps = 2000
