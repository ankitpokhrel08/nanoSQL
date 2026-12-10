"""M4 step 4: fused attention matches the manual one, shard mixing, overfitting one batch, exact resume."""

import numpy as np
import pytest
import torch

from nanosql.model.config import llama
from nanosql.model.gpt import GPT
from nanosql.training import pretrain, shards
from nanosql.training.shards import MixBatcher


def tiny(**kw):
    return llama(vocab_size=64, n_layer=2, n_head=4, n_kv_head=2, d_model=32, d_ff=88, block_size=32, dropout=0.0, **kw)


# ------------------------------------------------------------------------------------------ SDPA
def test_sdpa_matches_manual_attention():
    torch.manual_seed(0)
    a, b = GPT(tiny()), GPT(tiny(use_sdpa=True))
    b.load_state_dict(a.state_dict())
    a.eval(), b.eval()
    x = torch.randint(64, (3, 20))
    assert torch.allclose(a(x)[0], b(x)[0], atol=1e-5)


def test_sdpa_matches_with_kv_cache():
    """Generation goes through all three SDPA branches: prompt (causal), one new token, several new tokens."""
    torch.manual_seed(0)
    a, b = GPT(tiny()), GPT(tiny(use_sdpa=True))
    b.load_state_dict(a.state_dict())
    a.eval(), b.eval()
    x = torch.randint(64, (2, 12))
    outs = []
    for m in (a, b):
        c = m.new_cache(2)
        outs.append([m(x[:, :5], cache=c)[0], m(x[:, 5:6], cache=c)[0], m(x[:, 6:12], cache=c)[0]])
    for pa, pb in zip(*outs):
        assert torch.allclose(pa, pb, atol=1e-5)


# ------------------------------------------------------------------------------------------ shards
@pytest.fixture
def shard_dir(tmp_path):
    """Three sources; every token of a source has the same id, so a window tells where it came from."""
    for name, val, n in [("a0", 1, 5000), ("a1", 1, 15000), ("b", 2, 3000), ("c", 3, 3000)]:
        np.full(n, val, dtype=np.uint16).tofile(tmp_path / f"{name}.bin")
    (tmp_path / "meta.json").write_text("{}")
    return tmp_path


def test_mix_follows_weights_not_sizes(shard_dir):
    b = MixBatcher({"a0.bin+a1.bin": 0.85, "b.bin": 0.10, "c.bin": 0.05}, shard_dir, 16, 4000, "cpu", seed=0)
    x, y = b.get()
    assert x.shape == y.shape == (4000, 16)
    share = {v: (x[:, 0] == v).float().mean().item() for v in (1, 2, 3)}
    assert abs(share[1] - 0.85) < 0.02 and abs(share[2] - 0.10) < 0.02 and abs(share[3] - 0.05) < 0.015


def test_targets_are_inputs_shifted(tmp_path):
    np.arange(1000, dtype=np.uint16).tofile(tmp_path / "r.bin")
    x, y = MixBatcher({"r.bin": 1}, tmp_path, 8, 5, "cpu").get()
    assert torch.equal(x[:, 1:], y[:, :-1]) and torch.equal(y[:, -1], x[:, -1] + 1)


# ------------------------------------------------------------------------------------------ training
def test_full_size_model_overfits_one_batch():
    """The real M4 shape (8 x 512, GQA, SwiGLU, RoPE, SDPA) with a short context: a wiring bug would show here."""
    torch.manual_seed(0)
    cfg = llama(vocab_size=8192, n_layer=8, n_head=8, n_kv_head=2, d_model=512, d_ff=1408, block_size=32,
                dropout=0.0, use_sdpa=True)
    m = GPT(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    x = torch.randint(8192, (4, 32))
    y = torch.roll(x, -1, 1)
    for _ in range(60):
        loss = m(x, y)[1]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, loss.item()


def _cfg(tmp_path, **kw):
    t = pretrain.TrainConfig(run_name="m4test", doc_format="shards", tokenizer_path=str(tmp_path / "tok.json"),
                             train_mix={"a0.bin+a1.bin": 0.7, "b.bin": 0.3}, val_shards={"val": "c.bin"},
                             batch_size=4, grad_accum=2, max_steps=8, warmup_steps=2, eval_interval=4, eval_iters=2,
                             sql_eval_interval=0, log_interval=100, device="cpu", **kw)
    return t, tiny(use_sdpa=True)


@pytest.fixture
def env(tmp_path, shard_dir, monkeypatch):
    from nanosql.tokenizer.bpe import BPETokenizer

    tok = BPETokenizer()
    tok.train("SELECT a FROM b " * 20, 258)
    tok.save(tmp_path / "tok.json")
    monkeypatch.setattr(shards, "SHARDS", shard_dir)
    monkeypatch.setattr(pretrain, "RUNS_DIR", tmp_path / "runs")
    return tmp_path


def _weights(tmp_path, name="last.pt"):
    return torch.load(tmp_path / "runs" / "m4test" / "checkpoints" / name, weights_only=False)["model"]


def test_resume_gives_exactly_the_same_model(env):
    """Train 8 steps in one go, then 8 steps as 3 + resume 5: the final weights must be identical."""
    pretrain.train(*_cfg(env))
    straight = _weights(env)
    import shutil
    shutil.rmtree(env / "runs")
    pretrain.train(*_cfg(env, stop_at_step=3, resume=True))
    pretrain.train(*_cfg(env, resume=True))
    resumed = _weights(env)
    assert all(torch.equal(straight[k], resumed[k]) for k in straight)
