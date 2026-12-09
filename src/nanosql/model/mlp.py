"""Position-wise feed-forward network, GPT-2 style (M1): d -> d_ff -> GELU -> d, with d_ff = 4d by default.

Each token is processed on its own (no mixing across positions): attention moves information between tokens,
the MLP transforms it. use_swiglu replaces this with swiglu.SwiGLU.
"""

import torch.nn as nn
import torch.nn.functional as F

from nanosql.model.config import GPTConfig


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)  # writes into the residual stream -> scaled init (gpt.py)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))
