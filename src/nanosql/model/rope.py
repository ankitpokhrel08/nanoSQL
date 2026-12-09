"""Rotary position embedding, RoPE (Su et al. 2021, "RoFormer"). Used by LLaMA instead of learned positions.

Learned positions add a vector to each token *before* the blocks, so position is mixed into the content.
RoPE instead *rotates* q and k inside every attention layer, by an angle proportional to the position:

    pairs of dims (x0, x1), (x2, x3), ...: pair i at position m is rotated by angle m · θ_i,  θ_i = base^(-2i/d)

A rotation by angle a, then a dot product with a vector rotated by angle b, depends only on a - b. So
q_m · k_n depends on the *relative* offset m - n, never on m or n alone. Low pairs spin fast (fine
position), high pairs spin slowly (coarse position), like the hands of a clock.

    cos, sin = build_rope_cache(head_dim=64, max_len=256)        # (256, 64) each, fp32
    q = apply_rope(q, cos, sin, offset=0)                        # q: (B, heads, T, head_dim)

Rotary bundles the cache as non-persistent buffers (they move with .to(device), are not saved in checkpoints).
"""

import torch
import torch.nn as nn


def build_rope_cache(head_dim: int, max_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of m · θ_i for every position m and pair i, each repeated twice (once per dim of the pair)."""
    assert head_dim % 2 == 0
    theta = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)  # (head_dim/2,)
    angles = torch.outer(torch.arange(max_len, dtype=torch.float32), theta)  # (max_len, head_dim/2)
    angles = angles.repeat_interleave(2, dim=-1)  # [a0, a0, a1, a1, ...]: both dims of a pair share an angle
    return angles.cos(), angles.sin()


def rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    """(x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...): each pair turned by 90°."""
    pairs = x.unflatten(-1, (-1, 2))  # (..., head_dim/2, 2)
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0) -> torch.Tensor:
    """Rotate x (..., T, head_dim) as if its first token sits at position `offset` (the KV-cache position).
    2-D rotation of a pair: (x0, x1) -> (x0 cos a - x1 sin a, x1 cos a + x0 sin a) = x·cos a + rotate_pairs(x)·sin a.
    Computed in fp32: in fp16, angles up to 255 rad and their cos/sin lose too many digits."""
    T = x.size(-2)
    c, s = cos[offset : offset + T], sin[offset : offset + T]  # (T, head_dim), broadcast over batch and heads
    xf = x.float()
    return (xf * c + rotate_pairs(xf) * s).type_as(x)


class Rotary(nn.Module):
    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0):
        super().__init__()
        cos, sin = build_rope_cache(head_dim, max_len, base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return apply_rope(x, self.cos, self.sin, offset)
