"""Regression guard: the current model code must reproduce M1's recorded behaviour exactly.

The fixture comes from scripts/save_reference.py (run on the M1 code, before any M2 change). It needs the M1
checkpoint, which lives in artifacts/ (not in git), so this test skips on a fresh clone.
"""

import pytest
import torch

from nanosql.model.config import GPTConfig, gpt2, llama
from nanosql.model.gpt import GPT
from nanosql.paths import ARTIFACTS
from nanosql.training.pretrain import load_checkpoint

FIXTURE = ARTIFACTS / "fixtures" / "m1_reference.pt"


@pytest.fixture(scope="module")
def ref():
    if not FIXTURE.exists():
        pytest.skip("no M1 reference fixture: run scripts/save_reference.py")
    r = torch.load(FIXTURE, weights_only=False)
    from pathlib import Path
    if not Path(r["ckpt"]).exists():
        pytest.skip("M1 checkpoint missing")
    model, *_ = load_checkpoint(r["ckpt"], device="cpu")  # strict load: fails if any state_dict key changed
    return r, model


@torch.no_grad()
def test_logits_match_m1(ref):
    r, model = ref
    logits, _ = model(r["inputs"])
    torch.testing.assert_close(logits, r["logits"], atol=1e-5, rtol=0)


@torch.no_grad()
def test_greedy_generations_match_m1(ref):
    r, model = ref
    for prompt, gen in zip(r["prompts"], r["gens"]):
        out = model.generate(torch.tensor([prompt]), max_new_tokens=64, temperature=0)[0].tolist()
        assert out == gen


def test_gpt2_preset_is_m1_default():
    assert gpt2() == GPTConfig()
    c = GPTConfig()
    assert (c.d_ff, c.n_kv_head, c.head_dim) == (1536, 6, 64)


def test_derived_sizes_follow_d_model():
    c = GPTConfig(n_layer=3, n_head=4, d_model=128)  # configs/scaling/sql_1m.py
    assert (c.d_ff, c.n_kv_head) == (512, 4)


def test_config_validation():
    with pytest.raises(AssertionError):
        GPTConfig(n_head=6, n_kv_head=4)  # 6 query heads can't split into 4 groups
    with pytest.raises(AssertionError):
        GPTConfig(d_model=100, n_head=6)


def test_llama_preset_builds():
    c = llama()
    assert (c.use_rmsnorm, c.use_swiglu, c.use_rope, c.n_kv_head, c.bias, c.d_ff) == (True, True, True, 2, False, 1024)
    assert GPT(c).pos_emb is None
