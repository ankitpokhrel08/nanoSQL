"""GPTConfig: one dataclass, every architecture choice a flag. Defaults = M1 (GPT-2 style) exactly.

    cfg = gpt2()                      # M1
    cfg = llama()                     # nanoLLaMA: RMSNorm + SwiGLU + RoPE + GQA, no biases
    cfg = llama(n_kv_head=1)          # presets take overrides

M2 flags and the paper behind each:
    prenorm      Xiong et al. 2020        norm before each sublayer (False = 2017 post-norm, for E6 only)
    use_rmsnorm  Zhang & Sennrich 2019    LayerNorm -> RMSNorm (no centring, no bias)
    use_swiglu   Shazeer 2020             GELU MLP -> gated SiLU MLP (d_ff = 2/3 * 4d keeps params equal)
    use_rope     Su et al. 2021           learned position embeddings -> rotary positions inside attention
    n_kv_head    Ainslie et al. 2023      fewer K/V heads than Q heads (GQA); n_head = MHA, 1 = MQA
    bias         LLaMA (Touvron 2023)     LLaMA drops every bias in its linear layers
"""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    # unchanged from M1
    vocab_size: int = 2048
    block_size: int = 256  # max context length
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.1
    tie_weights: bool = True  # lm_head shares the token-embedding matrix

    # M2 flags (defaults = M1 behaviour)
    prenorm: bool = True
    use_rmsnorm: bool = False
    norm_eps: float = 1e-5
    use_swiglu: bool = False
    d_ff: int | None = None  # hidden width of the MLP; None -> 4 * d_model (GELU). SwiGLU preset: 2/3 of that
    use_rope: bool = False
    rope_base: float = 10000.0
    n_kv_head: int | None = None  # None -> n_head (plain multi-head attention)
    bias: bool = True
    use_sdpa: bool = False  # M4: fused attention kernel (F.scaled_dot_product_attention); same maths, faster
    scaled_resid_init: bool = True  # GPT-2 §2.3: residual projections start at std 0.02/sqrt(2·n_layer); False = 0.02

    def __post_init__(self):
        # None means "derive from the size", so the same flags work at every model size (configs/scaling/ etc.)
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        assert self.d_model % self.n_head == 0, "d_model must split evenly into heads"
        assert self.n_head % self.n_kv_head == 0, "each K/V head must serve a whole group of query heads"
        assert not self.use_rope or self.head_dim % 2 == 0, "RoPE rotates pairs of dims: head_dim must be even"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


def gpt2(**overrides) -> GPTConfig:
    """M1: pre-norm LayerNorm, GELU MLP (4d), learned positions, multi-head attention, biases."""
    return GPTConfig(**overrides)


def llama(**overrides) -> GPTConfig:
    """nanoLLaMA. d_ff = 1024 = 2/3 * 4 * 384, so SwiGLU's 3 matrices hold the same params as GELU's 2.
    n_kv_head = 2 is a starting point; E5 decides the final value."""
    base = dict(use_rmsnorm=True, use_swiglu=True, d_ff=1024, use_rope=True, n_kv_head=2, bias=False)
    return GPTConfig(**{**base, **overrides})

