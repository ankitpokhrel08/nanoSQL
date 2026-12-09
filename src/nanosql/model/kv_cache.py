"""KV cache for autoregressive generation.

Without a cache, generating token t+1 re-runs the model on all t previous tokens, although their keys and values
have not changed (causal attention: earlier tokens never look at later ones). The cache stores every layer's K and
V once, so each new token costs one position of compute instead of t. That is O(T) per token instead of O(T²).

Memory: 2 (K and V) · n_layer · batch · n_kv_head · max_len · head_dim · bytes per value. It holds n_kv_head heads,
before GQA expands them for the maths, which is how GQA shrinks the cache. Keys are stored after RoPE, so a
cached key never needs rotating again.

    cache = KVCache(n_layer, batch, n_kv_head, max_len, head_dim, dtype, device)
    k, v = cache.update(layer, k_new, v_new)   # write at cache.pos, return everything up to cache.pos + T_new
    cache.advance(T_new)                       # after the last layer: the new tokens are now in the past
"""

import torch


class KVCache:
    def __init__(self, n_layer: int, batch: int, n_kv_head: int, max_len: int, head_dim: int,
                 dtype: torch.dtype = torch.float32, device="cpu"):
        shape = (n_layer, batch, n_kv_head, max_len, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)  # preallocated: no reallocation per token
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.max_len = max_len
        self.pos = 0  # number of positions already stored (= offset of the next token)

    def update(self, layer: int, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """k_new, v_new: (B, n_kv_head, T_new, head_dim). Returns K, V for positions 0 .. pos + T_new."""
        end = self.pos + k_new.size(2)
        assert end <= self.max_len, f"KV cache full ({self.max_len} positions)"
        self.k[layer, :, :, self.pos : end] = k_new
        self.v[layer, :, :, self.pos : end] = v_new
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, n: int) -> None:
        self.pos += n

    def reset(self) -> None:
        self.pos = 0  # old values stay in memory but are never read: update() overwrites before returning them

    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() + self.v.numel() * self.v.element_size()
