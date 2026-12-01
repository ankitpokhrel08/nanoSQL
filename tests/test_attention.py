"""Checklist for CausalSelfAttention: must match PyTorch's reference implementation."""

import torch
import torch.nn.functional as F

from nanosql.model.gpt import CausalSelfAttention, GPTConfig


def reference(attn: CausalSelfAttention, x: torch.Tensor) -> torch.Tensor:
    B, T, C = x.shape
    q, k, v = attn.qkv(x).split(C, dim=2)
    q, k, v = (t.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2) for t in (q, k, v))
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return attn.out_proj(y.transpose(1, 2).contiguous().view(B, T, C))


def test_matches_sdpa():
    torch.manual_seed(0)
    cfg = GPTConfig(d_model=64, n_head=4, block_size=32, dropout=0.0)
    attn = CausalSelfAttention(cfg).eval()
    for T in (1, 7, 32):  # T < block_size: the mask must be cropped
        x = torch.randn(3, T, 64)
        torch.testing.assert_close(attn(x), reference(attn, x), atol=1e-5, rtol=1e-4)


def test_causal_in_attention():
    torch.manual_seed(0)
    cfg = GPTConfig(d_model=32, n_head=2, block_size=16, dropout=0.0)
    attn = CausalSelfAttention(cfg).eval()
    x = torch.randn(1, 10, 32)
    y = attn(x)
    x2 = x.clone()
    x2[:, 6:] = torch.randn(1, 4, 32)  # change the future
    torch.testing.assert_close(attn(x2)[:, :6], y[:, :6])
