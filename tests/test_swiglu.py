"""Step 2 checklist for SwiGLU (Shazeer 2020)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanosql.model.config import GPTConfig
from nanosql.model.gpt import GPT
from nanosql.model.mlp import MLP
from nanosql.model.swiglu import SwiGLU


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_shape():
    assert SwiGLU(64, 96)(torch.randn(2, 5, 64)).shape == (2, 5, 64)


def test_formula():
    torch.manual_seed(0)
    ff = SwiGLU(16, 24).eval()
    x = torch.randn(3, 16)
    expected = ff.w2(F.silu(ff.w1(x)) * ff.w3(x))
    torch.testing.assert_close(ff(x), expected)


def test_params_equal_gelu_mlp_at_d384():
    gelu = MLP(GPTConfig())  # d_ff = 4 * 384 = 1536
    swiglu = SwiGLU(384, 1024, bias=False)
    weights = lambda m: sum(p.numel() for n, p in m.named_parameters() if n.endswith("weight"))
    assert weights(gelu) == weights(swiglu) == 1_179_648


def test_whole_model_params_nearly_equal():
    """Weights match exactly; only biases differ (GELU: 1536 + 384, SwiGLU: 2·1024 + 384 per block)."""
    base, sw = GPT(GPTConfig()), GPT(GPTConfig(use_swiglu=True, d_ff=1024))
    assert sw.num_params() - base.num_params() == 6 * (2 * 1024 - 1536)


def test_residual_init_applied_to_w2():
    torch.manual_seed(0)
    model = GPT(GPTConfig(use_swiglu=True, d_ff=1024))
    target = 0.02 / math.sqrt(2 * model.cfg.n_layer)
    for b in model.blocks:
        assert abs(b.mlp.w2.weight.std().item() - target) < 0.1 * target  # down-projection: scaled
        assert abs(b.mlp.w1.weight.std().item() - 0.02) < 0.002  # gate / up: normal
