"""GPT-2-style decoder-only Transformer: embeddings -> blocks -> final norm -> tied output head.

Papers: Vaswani et al. 2017 (attention, blocks) · Radford et al. 2018, GPT-1 (decoder-only, GELU,
        learned positions, weight tying) · Radford et al. 2019, GPT-2 §2.3 (pre-norm, final LN, 1/sqrt(N) init)

    cfg = gpt2()                                # or llama(), see config.py
    model = GPT(cfg)
    logits, loss = model(idx, targets)          # idx: (B, T) long; loss is None if targets is None
    out = model.generate(idx, max_new_tokens=100, temperature=1.0, top_k=50)

One concept per file: config.py (flags) · attention.py (MHA/GQA) · mlp.py · swiglu.py · rmsnorm.py · rope.py ·
kv_cache.py · block.py (assembles a block) · gpt.py (this: embeddings, blocks, head, generation).

What changed from the 2017 encoder-decoder:
    encoder + cross-attention   -> removed; only masked self-attention remains     (GPT-1)
    ReLU                        -> GELU                                             (GPT-1)
    sinusoidal positions        -> learned nn.Embedding                             (GPT-1)
    separate output matrix      -> tied to the token embedding                      (GPT-1)
    post-norm                   -> pre-norm + a final LayerNorm                     (GPT-2)
    default init                -> N(0, 0.02); residual projections / sqrt(2 * n_layer)  (GPT-2)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanosql.model.block import Block, make_norm
from nanosql.model.config import GPTConfig
from nanosql.model.kv_cache import KVCache
from nanosql.model.rope import Rotary

class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.use_rope:
            # positions enter inside attention (q and k are rotated), so there is no position embedding at all
            self.pos_emb = None
            self.rope = Rotary(cfg.head_dim, cfg.block_size, cfg.rope_base)
        else:
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)  # learned positions (GPT-1)
            self.rope = None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = make_norm(cfg)  # final LayerNorm: pre-norm leaves the last block un-normalised
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # weight tying: one matrix both reads tokens in and scores them out (saves vocab * d params)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 §2.3: every block adds to the residual stream twice (attn + mlp), so the stream's variance grows
        # with depth. Scale the layers that write into it by 1/sqrt(N), N = 2 * n_layer.
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layer) if cfg.scaled_resid_init else 0.02
        for name, p in self.named_parameters():
            if name.endswith(("attn.out_proj.weight", "mlp.fc2.weight", "mlp.w2.weight")):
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
        if non_embedding and self.pos_emb is not None:
            n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, cache: KVCache | None = None):
        """idx: (B, T) token ids. With a cache, idx holds only the *new* tokens; they sit at positions
        cache.pos .. cache.pos + T - 1 and attend to everything cached before them."""
        B, T = idx.shape
        offset = cache.pos if cache is not None else 0
        assert offset + T <= self.cfg.block_size, f"positions up to {offset + T} > block_size {self.cfg.block_size}"
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(offset, offset + T, device=idx.device))  # (B, T, d) + (T, d)
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            x = block(x, rope=self.rope, cache=cache, layer=i)
        if cache is not None:
            cache.advance(T)  # every layer has stored this step's K/V
        logits = self.lm_head(self.ln_f(x))  # (B, T, vocab)

        loss = None
        if targets is not None:
            # every position predicts the next token: T training examples per sequence
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def new_cache(self, batch: int) -> KVCache:
        p = next(self.parameters())
        c = self.cfg
        return KVCache(c.n_layer, batch, c.n_kv_head, c.block_size, c.head_dim, dtype=p.dtype, device=p.device)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, stop_token: int | None = None, use_cache: bool = True) -> torch.Tensor:
        """Autoregressive sampling. temperature == 0 -> greedy (argmax).

        use_cache=False re-runs the whole context (last block_size tokens) for every new token.
        use_cache=True runs the prompt once ("prefill"), then feeds one token per step ("decode"). When the
        context reaches block_size, the window has to slide; learned positions and the cached keys are tied to
        absolute positions, so the cache is rebuilt from the last block_size tokens, exactly what the uncached
        path computes. Both paths give the same logits (tests/test_kv_cache.py)."""
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        cache = self.new_cache(idx.size(0)) if use_cache else None
        new = idx  # tokens the model has not seen yet
        for _ in range(max_new_tokens):
            if cache is None or cache.pos + new.size(1) > self.cfg.block_size:
                if cache is not None:
                    cache.reset()
                new = idx[:, -self.cfg.block_size:]  # positions only go up to block_size
            new = new[:, -self.cfg.block_size:]
            logits, _ = self(new, cache=cache)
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
            new = next_id
            if stop_token is not None:
                finished |= next_id.squeeze(1) == stop_token
                if finished.all():
                    break
        return idx
