"""Checklist for CausalSelfAttention: must match PyTorch's reference implementation."""

import torch
import torch.nn.functional as F

from nanosql.model.attention import CausalSelfAttention
from nanosql.model.config import GPTConfig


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


# ---------------------------------------------------------------------------- GQA (Step 5)
import pytest  # noqa: E402

from nanosql.model.attention import mha_to_gqa  # noqa: E402


@pytest.mark.parametrize("n_kv_head", [4, 2, 1])
def test_gqa_runs_and_is_causal(n_kv_head):
    torch.manual_seed(0)
    attn = CausalSelfAttention(GPTConfig(d_model=64, n_head=4, n_kv_head=n_kv_head, block_size=16, dropout=0.0)).eval()
    x = torch.randn(2, 10, 64)
    y = attn(x)
    x2 = x.clone()
    x2[:, 6:] += 1
    assert y.shape == (2, 10, 64)
    torch.testing.assert_close(attn(x2)[:, :6], y[:, :6])


def test_gqa_equals_mha_with_shared_kv_heads():
    """GQA with g K/V heads == MHA whose K/V heads are copies within each group."""
    torch.manual_seed(0)
    gqa = CausalSelfAttention(GPTConfig(d_model=64, n_head=4, n_kv_head=2, block_size=16, dropout=0.0)).eval()
    mha = CausalSelfAttention(GPTConfig(d_model=64, n_head=4, block_size=16, dropout=0.0)).eval()
    q, k, v = gqa.qkv.weight.split([64, 32, 32])
    qb, kb, vb = gqa.qkv.bias.split([64, 32, 32])
    dup = lambda t: t.unflatten(0, (2, 16)).repeat_interleave(2, dim=0).flatten(0, 1)  # head0,head0,head1,head1
    with torch.no_grad():
        mha.qkv.weight.copy_(torch.cat([q, dup(k), dup(v)]))
        mha.qkv.bias.copy_(torch.cat([qb, dup(kb), dup(vb)]))
        mha.out_proj.load_state_dict(gqa.out_proj.state_dict())
    x = torch.randn(2, 9, 64)
    torch.testing.assert_close(gqa(x), mha(x), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("n_kv_head", [6, 3, 2, 1])
def test_gqa_param_savings(n_kv_head):
    from nanosql.model.gpt import GPT

    saved = GPT(GPTConfig()).num_params() - GPT(GPTConfig(n_kv_head=n_kv_head)).num_params()
    per_layer = 2 * (6 - n_kv_head) * 64 * (384 + 1)  # K and V: fewer output rows (weights + biases)
    assert saved == 6 * per_layer


def test_mha_to_gqa():
    from nanosql.model.gpt import GPT

    torch.manual_seed(0)
    sd = GPT(GPTConfig()).state_dict()
    same = mha_to_gqa(sd, n_head=6, n_kv_head=6)
    assert all(torch.equal(same[k], sd[k]) for k in sd)
    pooled = mha_to_gqa(sd, n_head=6, n_kv_head=2)
    gqa = GPT(GPTConfig(n_kv_head=2))
    gqa.load_state_dict(pooled)  # strict: every shape must fit
    w = sd["blocks.0.attn.qkv.weight"]
    k_heads = w[384:768].view(6, 64, 384)
    torch.testing.assert_close(pooled["blocks.0.attn.qkv.weight"][384:448], k_heads[0:3].mean(0))  # group 0 = heads 0-2
