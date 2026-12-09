"""Step 4 checklist for RoPE (Su et al. 2021)."""

import torch

from nanosql.model.config import GPTConfig
from nanosql.model.gpt import GPT
from nanosql.model.rope import apply_rope, build_rope_cache, rotate_pairs

D = 64
COS, SIN = build_rope_cache(D, max_len=256)


def at(x, pos):
    """Rotate a single vector x (D,) as if it sat at position pos."""
    return apply_rope(x.view(1, 1, 1, D), COS, SIN, offset=pos).view(D)


def test_cache_shape_and_dtype():
    assert COS.shape == SIN.shape == (256, D) and COS.dtype == torch.float32


def test_position_zero_is_identity():
    x = torch.randn(D)
    torch.testing.assert_close(at(x, 0), x)


def test_rotation_keeps_norm():
    x = torch.randn(D)
    for p in (1, 17, 255):
        torch.testing.assert_close(at(x, p).norm(), x.norm())


def test_dot_product_depends_only_on_relative_position():
    torch.manual_seed(0)
    q, k = torch.randn(D), torch.randn(D)
    near = at(q, 5) @ at(k, 3)
    far = at(q, 105) @ at(k, 103)  # same gap of 2
    torch.testing.assert_close(near, far, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(near, at(q, 5) @ at(k, 1), atol=1e-3)  # a different gap changes it


def test_rotate_pairs():
    assert rotate_pairs(torch.tensor([1.0, 2, 3, 4])).tolist() == [-2, 1, -4, 3]


def test_matches_complex_number_reference():
    """In complex form, RoPE multiplies each pair (x0 + i x1) by e^{i m θ}."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 10, D)
    theta = 10000.0 ** (-torch.arange(0, D, 2).float() / D)
    rot = torch.polar(torch.ones(10, D // 2), torch.outer(torch.arange(7, 17).float(), theta))  # positions 7..16
    ref = torch.view_as_real(torch.view_as_complex(x.unflatten(-1, (-1, 2))) * rot).flatten(-2)
    torch.testing.assert_close(apply_rope(x, COS, SIN, offset=7), ref, atol=1e-5, rtol=1e-5)


def test_fp16_input_stays_fp16():
    y = apply_rope(torch.randn(1, 1, 4, D, dtype=torch.float16), COS, SIN, offset=200)
    assert y.dtype == torch.float16 and torch.isfinite(y).all()


def test_model_has_no_position_embedding_and_no_rope_in_state_dict():
    m = GPT(GPTConfig(use_rope=True))
    assert m.pos_emb is None
    assert not any("cos" in k or "sin" in k for k in m.state_dict())  # rebuilt at init, not saved
    assert GPT(GPTConfig()).num_params() - m.num_params() == 256 * 384  # the learned position table is gone
