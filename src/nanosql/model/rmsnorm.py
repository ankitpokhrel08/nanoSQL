"""RMSNorm (Zhang & Sennrich 2019, "Root Mean Square Layer Normalization"). Used by LLaMA instead of LayerNorm.

    y = x / sqrt(mean(x²) + eps) * weight            (over the last dim)

LayerNorm does two things: re-centre (subtract the mean) and re-scale (divide by the std), then adds a learned
gain and bias. The paper's finding: the re-scaling is what stabilises training; the re-centring is not needed.
Dropping it removes the mean, the bias and a reduction, and the output keeps the direction of x exactly.

    norm = RMSNorm(384, eps=1e-5)
    y = norm(x)                                       # x: (..., 384), any float dtype; y has x's dtype
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps  # keeps the division finite when x is all zeros
        self.weight = nn.Parameter(torch.ones(dim))  # per-channel gain, starts as the identity; no bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in fp32: under fp16 autocast, squaring values above ~256 overflows (max fp16 is 65,504),
        # and the mean of many small squares loses precision.
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)  # 1 / sqrt(mean(x²) + eps)
        # Cast back *before* the gain, as LLaMA does: the gain then runs in the model's dtype, like any other layer.
        return (xf * inv_rms).type_as(x) * self.weight
