"""One Transformer block: attention (tokens talk to each other) + MLP (each token thinks alone).

This is where the concept files are assembled. M2 adds two small factories here:
    make_norm(cfg) -> nn.LayerNorm or RMSNorm      (Step 1)
    make_mlp(cfg)  -> MLP or SwiGLU                 (Step 2)
"""

import torch.nn as nn

from nanosql.model.attention import CausalSelfAttention
from nanosql.model.config import GPTConfig
from nanosql.model.mlp import MLP
from nanosql.model.rmsnorm import RMSNorm
from nanosql.model.swiglu import SwiGLU


def make_norm(cfg: GPTConfig) -> nn.Module:
    """LayerNorm (M1) or RMSNorm (use_rmsnorm). Used for both block norms and the final norm in gpt.py."""
    if cfg.use_rmsnorm:
        return RMSNorm(cfg.d_model, eps=cfg.norm_eps)
    return nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps, bias=cfg.bias)


def make_mlp(cfg: GPTConfig) -> nn.Module:
    """GELU MLP (M1) or SwiGLU (use_swiglu). Both read cfg.d_ff as their hidden width."""
    if cfg.use_swiglu:
        return SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout, bias=cfg.bias)
    return MLP(cfg)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.prenorm = cfg.prenorm
        self.ln1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = make_mlp(cfg)

    def forward(self, x, rope=None, cache=None, layer: int = 0):
        attn = lambda h: self.attn(h, rope=rope, cache=cache, layer=layer)
        if self.prenorm:
            # GPT-2: normalise the *input* of each sublayer; the residual path x stays an untouched sum,
            # so gradients flow straight from the loss to the first layer.
            x = x + attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
        else:
            # 2017 original: normalise *after* the residual add.
            x = self.ln1(x + attn(x))
            x = self.ln2(x + self.mlp(x))
        return x
