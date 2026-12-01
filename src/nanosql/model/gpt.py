"""GPT-2-style decoder-only Transformer.

Papers: Vaswani et al. 2017 (attention, blocks) · Radford et al. 2018, GPT-1 (decoder-only, GELU,
        learned positions, weight tying) · Radford et al. 2019, GPT-2 §2.3 (pre-norm, final LN, 1/sqrt(N) init)
Later papers become flags on GPTConfig (use_rope, use_rmsnorm, ...) with their code in sibling modules.

    cfg = GPTConfig(vocab_size=2048)
    model = GPT(cfg)
    logits, loss = model(idx, targets)          # idx: (B, T) long; loss is None if targets is None
    out = model.generate(idx, max_new_tokens=100, temperature=1.0, top_k=50)

What changed from the 2017 encoder-decoder:
    encoder + cross-attention   -> removed; only masked self-attention remains     (GPT-1)
    ReLU                        -> GELU                                             (GPT-1)
    sinusoidal positions        -> learned nn.Embedding                             (GPT-1)
    separate output matrix      -> tied to the token embedding                      (GPT-1)
    post-norm                   -> pre-norm + a final LayerNorm                     (GPT-2)
    default init                -> N(0, 0.02); residual projections / sqrt(2 * n_layer)  (GPT-2)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 2048
    block_size: int = 256  # max context length
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.1
    # feature flags: one config-driven model, every paper = a flag
    prenorm: bool = True  # GPT-2 (True) vs original Transformer post-norm (False)


class CausalSelfAttention(nn.Module):
    """Masked multi-head self-attention: softmax(QKᵀ / sqrt(d_head) + mask) V, per head."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.d_head = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)  # q, k, v in one matmul, in that order
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)  # writes into the residual stream -> scaled init
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # lower-triangular: position t may attend to 0..t only. A buffer moves with .to(device), isn't trained.
        self.register_buffer(
            "mask", torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(1, 1, cfg.block_size, cfg.block_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, d_head): each head attends independently in its own subspace
        q, k, v = (t.view(B, T, self.n_head, self.d_head).transpose(1, 2) for t in (q, k, v))

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, h, T, T); scale keeps softmax unsaturated
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))  # no peeking at the future
        att = self.attn_drop(F.softmax(att, dim=-1))

        y = att @ v  # (B, h, T, d_head)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # concatenate heads
        return self.resid_drop(self.out_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward: d -> 4d -> GELU -> d."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.fc2 = nn.Linear(4 * cfg.d_model, cfg.d_model)  # residual projection -> scaled init
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    """One Transformer block: attention (tokens talk to each other) + MLP (each token thinks alone)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.prenorm = cfg.prenorm
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x):
        if self.prenorm:
            # GPT-2: normalise the *input* of each sublayer; the residual path x stays an untouched sum,
            # so gradients flow straight from the loss to the first layer.
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
        else:
            # 2017 original: normalise *after* the residual add.
            x = self.ln1(x + self.attn(x))
            x = self.ln2(x + self.mlp(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)  # learned positions (GPT-1)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)  # final LayerNorm: pre-norm leaves the last block un-normalised
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # weight tying: one matrix both reads tokens in and scores them out (saves vocab * d params)
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 §2.3: every block adds to the residual stream twice (attn + mlp), so the stream's variance grows
        # with depth. Scale the layers that write into it by 1/sqrt(N), N = 2 * n_layer.
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for name, p in self.named_parameters():
            if name.endswith("attn.out_proj.weight") or name.endswith("mlp.fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        """Unique parameter count (tied weights counted once)."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, d) + (T, d) broadcasts
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))  # (B, T, vocab)

        loss = None
        if targets is not None:
            # every position predicts the next token: T training examples per sequence
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, stop_token: int | None = None) -> torch.Tensor:
        """Autoregressive sampling. temperature == 0 -> greedy (argmax).
        No KV cache yet: each step re-runs the whole context."""
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            context = idx[:, -self.cfg.block_size:]  # positions only go up to block_size
            logits, _ = self(context)
            logits = logits[:, -1, :]  # only the last position predicts the next token

            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature  # < 1 sharper, > 1 flatter
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))  # drop the long tail
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)
            if stop_token is not None:
                finished |= next_id.squeeze(1) == stop_token
                if finished.all():
                    break
        return idx
