"""Step 1 checklist for RMSNorm (Zhang & Sennrich 2019). Skips until src/nanosql/model/rmsnorm.py exists.

    y = x / sqrt(mean(x**2) + eps) * weight          (over the last dim; no mean subtraction, no bias)
"""

import pytest
import torch

rmsnorm = pytest.importorskip("nanosql.model.rmsnorm")
RMSNorm = rmsnorm.RMSNorm


def test_only_a_weight_initialised_to_one():
    n = RMSNorm(384, eps=1e-5)
    params = dict(n.named_parameters())
    assert list(params) == ["weight"], "RMSNorm has a gain but no bias"
    assert torch.equal(params["weight"], torch.ones(384))


def test_output_has_unit_rms():
    torch.manual_seed(0)
    x = torch.randn(4, 10, 384) * 7 + 3
    y = RMSNorm(384, eps=1e-5)(x)
    rms = y.pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=0)


def test_no_centring():
    """LayerNorm subtracts the mean; RMSNorm must not. Shifting x by a constant changes RMSNorm's output, and the
    output keeps x's direction exactly (y is x rescaled)."""
    torch.manual_seed(0)
    x = torch.randn(2, 5, 64) + 4.0  # clearly non-zero mean
    n = RMSNorm(64, eps=1e-5)
    y = n(x)
    expected = x / x.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
    torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)
    assert y.mean(-1).abs().min() > 0.5, "output mean should stay non-zero (no centring)"


def test_scale_invariant():
    torch.manual_seed(0)
    x = torch.randn(3, 64)
    n = RMSNorm(64, eps=1e-8)
    torch.testing.assert_close(n(x * 50.0), n(x), atol=1e-5, rtol=1e-4)


def test_learned_weight_scales_each_channel():
    torch.manual_seed(0)
    n = RMSNorm(8, eps=1e-5)
    with torch.no_grad():
        n.weight.copy_(torch.arange(1.0, 9.0))
    x = torch.randn(2, 8)
    unit = x / x.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
    torch.testing.assert_close(n(x), unit * torch.arange(1.0, 9.0), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not hasattr(torch.nn, "RMSNorm"), reason="torch < 2.4 has no nn.RMSNorm")
def test_matches_torch_reference():
    torch.manual_seed(0)
    x = torch.randn(4, 16, 384)
    ours, ref = RMSNorm(384, eps=1e-5), torch.nn.RMSNorm(384, eps=1e-5)
    with torch.no_grad():
        w = torch.rand(384) + 0.5
        ours.weight.copy_(w)
        ref.weight.copy_(w)
    torch.testing.assert_close(ours(x), ref(x), atol=1e-5, rtol=1e-5)


def test_fp16_input_computed_in_fp32():
    """300² = 90,000 overflows fp16 (max 65,504): squaring in fp16 gives inf and the output collapses to 0/nan.
    Computing in fp32 and casting back gives a finite fp16 result."""
    x = torch.full((2, 64), 300.0, dtype=torch.float16)
    y = RMSNorm(64, eps=1e-5).half()(x)
    assert y.dtype == torch.float16, "cast the result back to the input dtype"
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.float(), torch.ones(2, 64), atol=1e-3, rtol=0)


def test_gradients_flow():
    x = torch.randn(2, 5, 32, requires_grad=True)
    n = RMSNorm(32, eps=1e-5)
    n(x).sum().backward()
    assert x.grad is not None and n.weight.grad is not None


def test_model_uses_rmsnorm_everywhere():
    from nanosql.model.config import GPTConfig
    from nanosql.model.gpt import GPT

    base, rms = GPT(GPTConfig()), GPT(GPTConfig(use_rmsnorm=True))
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in rms.modules())
    assert sum(isinstance(m, RMSNorm) for m in rms.modules()) == 2 * 6 + 1  # 2 per block + final
    assert base.num_params() - rms.num_params() == 13 * 384  # one bias vector per norm is gone
