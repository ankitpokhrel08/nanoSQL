"""SwiGLU feed-forward (Shazeer 2020, "GLU Variants Improve Transformer"). Used by PaLM and LLaMA.

    SwiGLU(x) = w2( silu(w1 x) * w3 x )           silu(z) = z * sigmoid(z)

The GELU MLP computes w2(gelu(w1 x)): one projection decides both *what* to pass and *how much*. A gated linear
unit (GLU) splits those jobs: w3 x is the content, silu(w1 x) is a per-channel gate (≈ 0 closes it, large opens it),
and the elementwise product lets the network switch features on and off depending on the input.

Parameter budget: three d x d_ff matrices instead of two, so d_ff shrinks to 2/3 · 4d to keep params equal.
At d = 384: GELU 2 · 384 · 1536 = 1,179,648 = SwiGLU 3 · 384 · 1024.

    ff = SwiGLU(384, 1024)
    y = ff(x)                                      # x: (..., 384) -> (..., 384)

Names follow the LLaMA code: w1 = gate, w3 = up, w2 = down (w2 writes into the residual stream -> scaled init).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=bias)  # gate
        self.w3 = nn.Linear(d_model, d_ff, bias=bias)  # up: the content that gets gated
        self.w2 = nn.Linear(d_ff, d_model, bias=bias)  # down: back to the residual stream
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))
