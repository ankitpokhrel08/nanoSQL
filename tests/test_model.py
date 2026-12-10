"""Checklist for model/gpt.py."""

import math

import pytest
import torch

from nanosql.model.config import GPTConfig
from nanosql.model.gpt import GPT

TINY = dict(vocab_size=100, block_size=32, n_layer=2, n_head=2, d_model=32, dropout=0.0)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(**TINY)).eval()


def test_forward_shapes(model):
    idx = torch.randint(0, 100, (4, 20))
    logits, loss = model(idx)
    assert logits.shape == (4, 20, 100) and loss is None
    logits, loss = model(idx, idx)
    assert loss.ndim == 0
    # at init, predictions are ~uniform: loss ≈ ln(vocab)
    assert abs(loss.item() - math.log(100)) < 0.5


def test_causal(model):
    """Changing token t+1 must not change logits at positions <= t."""
    idx = torch.randint(0, 100, (1, 16))
    logits, _ = model(idx)
    idx2 = idx.clone()
    idx2[0, 9:] = (idx2[0, 9:] + 1) % 100
    logits2, _ = model(idx2)
    torch.testing.assert_close(logits[:, :9], logits2[:, :9])
    assert not torch.allclose(logits[:, 9:], logits2[:, 9:])


def test_weight_tying(model):
    assert model.lm_head.weight is model.tok_emb.weight


def test_param_count():
    cfg = GPTConfig(vocab_size=4096, block_size=256, n_layer=6, n_head=6, d_model=384)
    m = GPT(cfg)
    L, d, V, T = cfg.n_layer, cfg.d_model, cfg.vocab_size, cfg.block_size
    # per block: qkv 3d²+3d, out_proj d²+d, fc1 4d²+4d, fc2 4d²+d, two LayerNorms 4d  -> 12d² + 13d
    exact = L * (12 * d * d + 13 * d) + V * d + T * d + 2 * d  # + ln_f; lm_head tied (no extra)
    assert m.num_params() == exact
    approx = 12 * L * d * d + V * d
    assert abs(m.num_params() - approx) / approx < 0.02  # the formula from Phase1.md


def test_init():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=1000, n_layer=8, d_model=512, n_head=8)
    m = GPT(cfg)
    resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)
    for b in m.blocks:
        assert abs(b.attn.out_proj.weight.std().item() - resid_std) < 0.1 * resid_std
        assert abs(b.mlp.fc2.weight.std().item() - resid_std) < 0.1 * resid_std
        assert abs(b.mlp.fc1.weight.std().item() - 0.02) < 0.002
        assert b.mlp.fc1.bias.abs().max().item() == 0
    assert abs(m.tok_emb.weight.std().item() - 0.02) < 0.002


def test_prenorm_flag_changes_forward():
    torch.manual_seed(0)
    a = GPT(GPTConfig(**TINY, prenorm=True)).eval()
    b = GPT(GPTConfig(**TINY, prenorm=False)).eval()
    b.load_state_dict(a.state_dict())  # same weights, different wiring
    idx = torch.randint(0, 100, (2, 10))
    assert not torch.allclose(a(idx)[0], b(idx)[0])


def test_generate(model):
    idx = torch.zeros(2, 1, dtype=torch.long)
    out = model.generate(idx, max_new_tokens=40, temperature=1.0, top_k=10)  # 41 > block_size: must crop
    assert out.shape == (2, 41)
    g1 = model.generate(idx, max_new_tokens=5, temperature=0)
    g2 = model.generate(idx, max_new_tokens=5, temperature=0)
    assert torch.equal(g1, g2)  # greedy is deterministic


def test_overfit_one_batch():
    """The single most useful training-bug detector: a model must memorise one batch."""
    torch.manual_seed(0)
    m = GPT(GPTConfig(**TINY)).train()
    x = torch.randint(0, 100, (4, 32))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, f"loss stuck at {loss.item():.3f}"


# ---------------------------------------------------------------------------- every flag alone + both presets (Step 6)
from nanosql.model.config import llama  # noqa: E402

VARIANTS = {
    "gpt2": {},
    "rmsnorm": dict(use_rmsnorm=True),
    "swiglu": dict(use_swiglu=True, d_ff=64),
    "rope": dict(use_rope=True),
    "gqa": dict(n_head=4, n_kv_head=2),
    "mqa": dict(n_head=4, n_kv_head=1),
    "no_bias": dict(bias=False),
    "postnorm": dict(prenorm=False),
}


def build(name):
    torch.manual_seed(0)
    if name == "llama":
        return GPT(llama(**{**TINY, "n_head": 4, "d_ff": 64}))
    return GPT(GPTConfig(**{**TINY, **VARIANTS[name]}))


@pytest.mark.parametrize("name", [*VARIANTS, "llama"])
def test_variant_is_causal(name):
    m = build(name).eval()
    idx = torch.randint(0, 100, (2, 20))
    idx2 = idx.clone()
    idx2[:, 12:] = (idx2[:, 12:] + 1) % 100
    torch.testing.assert_close(m(idx)[0][:, :12], m(idx2)[0][:, :12])


@pytest.mark.parametrize("name", [*VARIANTS, "llama"])
def test_variant_overfits_one_batch(name):
    m = build(name).train()
    x = torch.randint(0, 100, (4, 32))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"{name:9s} {m.num_params():>8,} params  final loss {loss.item():.4f}")
    assert loss.item() < 0.1, f"{name}: loss stuck at {loss.item():.3f}"


def test_no_bias_means_no_bias_anywhere():
    m = GPT(llama())
    assert not [n for n, _ in m.named_parameters() if n.endswith("bias")]


def test_scaled_resid_init_flag():
    torch.manual_seed(0)
    plain = GPT(GPTConfig(n_layer=24, scaled_resid_init=False))
    assert abs(plain.blocks[0].mlp.fc2.weight.std().item() - 0.02) < 0.002  # not divided by sqrt(48)
