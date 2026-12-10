"""Causal self-attention (Vaswani 2017) with grouped-query attention, RoPE hooks and a KV cache.

    softmax(Q Kᵀ / sqrt(d_head) + causal mask) V,   per head

GQA (Ainslie et al. 2023): n_head query heads share n_kv_head key/value heads, each K/V head serving a group of
n_head / n_kv_head query heads. n_kv_head = n_head is plain multi-head attention (M1), n_kv_head = 1 is multi-query
attention. Fewer K/V heads -> smaller K/V projections and, more importantly, a smaller KV cache.

The forward pass, with shapes for B batch, T new tokens, h = n_head, g = n_kv_head, d = head_dim:
    qkv projection          q (B, h, T, d)   k, v (B, g, T, d)
    RoPE (if given)         rotate q and k by their absolute positions (offset .. offset+T-1)
    KV cache (if given)     append k, v; get back all S = offset + T positions: k, v (B, g, S, d)
    GQA expand              repeat each K/V head h/g times -> (B, h, S, d). Done *after* the cache, so it stores g heads
    attention               scores (B, h, T, S), masked so query offset+i sees keys 0 .. offset+i only

Rope and cache are passed in by the caller (gpt.py), so this file imports neither.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanosql.model.config import GPTConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head, self.n_kv_head, self.d_head = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        self.q_dim, self.kv_dim = cfg.n_head * cfg.head_dim, cfg.n_kv_head * cfg.head_dim
        # q, k, v in one matmul, in that order. With GQA, k and v are narrower than q.
        self.qkv = nn.Linear(cfg.d_model, self.q_dim + 2 * self.kv_dim, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)  # writes into the residual stream
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.use_sdpa = cfg.use_sdpa
        self.resid_drop = nn.Dropout(cfg.dropout)
        # lower-triangular: position t may attend to 0..t only. A buffer moves with .to(device), isn't trained.
        self.register_buffer(
            "mask", torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(1, 1, cfg.block_size, cfg.block_size)
        )

    def forward(self, x: torch.Tensor, rope=None, cache=None, layer: int = 0) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split([self.q_dim, self.kv_dim, self.kv_dim], dim=2)
        # (B, T, heads * d) -> (B, heads, T, d): each head attends independently in its own subspace
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)

        offset = cache.pos if cache is not None else 0  # absolute position of the first new token
        if rope is not None:
            q, k = rope(q, offset), rope(k, offset)
        if cache is not None:
            k, v = cache.update(layer, k, v)  # (B, g, offset + T, d)
        if self.n_kv_head != self.n_head:
            rep = self.n_head // self.n_kv_head  # query heads per K/V head
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)  # heads 0..rep-1 share K/V 0

        S = k.size(2)
        if self.use_sdpa:
            y = self._sdpa(q, k, v, offset, T, S)
            return self.resid_drop(self.out_proj(y.transpose(1, 2).contiguous().view(B, T, C)))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, h, T, S); scale keeps softmax unsaturated
        # rows = new queries (absolute positions offset..offset+T-1), cols = all keys 0..S-1. For one decoded token
        # the row is all ones: it may see every cached position (is_causal on a 1 x S matrix would hide them).
        att = att.masked_fill(self.mask[:, :, offset : offset + T, :S] == 0, float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))

        y = att @ v  # (B, h, T, d)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # concatenate heads
        return self.resid_drop(self.out_proj(y))


    def _sdpa(self, q, k, v, offset: int, T: int, S: int) -> torch.Tensor:
        """The same attention in one fused PyTorch call (F.scaled_dot_product_attention). It picks a kernel that
        never builds the (T, S) score matrix in memory: FlashAttention on Ampere+ GPUs, "memory-efficient"
        attention on a T4. Same maths, so the outputs match the manual version up to float rounding."""
        p = self.attn_drop.p if self.training else 0.0
        if offset == 0:  # training, or the first (prompt) step of generation: plain causal mask
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        if T == 1:  # one new token with a KV cache: it may see every cached position
            return F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        mask = self.mask[:, :, offset : offset + T, :S].bool()  # several new tokens after a cache
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)


def mha_to_gqa(state_dict: dict, n_head: int, n_kv_head: int) -> dict:
    """Convert an MHA checkpoint to GQA by mean-pooling each group's K and V heads (Ainslie et al. 2023, §2.1).
    The pooled model starts close to the original and recovers with a little extra training ("uptraining")."""
    out = dict(state_dict)
    for name, w in state_dict.items():
        if not name.endswith(("attn.qkv.weight", "attn.qkv.bias")):
            continue
        d_head = w.size(0) // (3 * n_head)
        q, k, v = w.split(n_head * d_head, dim=0)  # MHA layout: [q; k; v], each n_head * d_head rows
        group = n_head // n_kv_head

        def pool(t):  # (n_head * d_head, ...) -> (n_kv_head * d_head, ...): average the heads of each group
            return t.reshape(n_kv_head, group, d_head, *t.shape[1:]).mean(1).reshape(n_kv_head * d_head, *t.shape[1:])

        out[name] = torch.cat([q, pool(k), pool(v)], dim=0)
    return out
