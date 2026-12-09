"""Step 3 checklist: the KV cache must change speed, never results."""

import pytest
import torch

from nanosql.model.config import GPTConfig, llama
from nanosql.model.gpt import GPT
from nanosql.model.kv_cache import KVCache

CONFIGS = {
    "gpt2": GPTConfig(vocab_size=64, block_size=48, n_layer=2, n_head=4, d_model=32, dropout=0.0),
    "rope": GPTConfig(vocab_size=64, block_size=48, n_layer=2, n_head=4, d_model=32, dropout=0.0, use_rope=True),
    "gqa": GPTConfig(vocab_size=64, block_size=48, n_layer=2, n_head=4, d_model=32, dropout=0.0, n_kv_head=1),
    "llama": llama(vocab_size=64, block_size=48, n_layer=2, n_head=4, d_model=32, dropout=0.0, d_ff=64),
}


def model_for(name):
    torch.manual_seed(0)
    return GPT(CONFIGS[name]).eval()


@pytest.mark.parametrize("name", CONFIGS)
def test_cached_logits_match_uncached_every_step(name):
    model = model_for(name)
    idx = torch.randint(0, 64, (2, 30))
    full, _ = model(idx)  # one uncached pass: logits for every position
    cache = model.new_cache(2)
    step_logits = [model(idx[:, :10], cache=cache)[0]]  # prefill 10 tokens
    for t in range(10, 30):  # then decode one token at a time
        step_logits.append(model(idx[:, t : t + 1], cache=cache)[0])
    torch.testing.assert_close(torch.cat(step_logits, dim=1), full, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", CONFIGS)
def test_cached_greedy_equals_uncached(name):
    """3 prompts x 100 new tokens: runs past block_size (48), so the sliding-window rebuild is exercised too."""
    model = model_for(name)
    for seed in range(3):
        prompt = torch.randint(0, 64, (1, 5 + seed), generator=torch.Generator().manual_seed(seed))
        a = model.generate(prompt, 100, temperature=0, use_cache=True)
        b = model.generate(prompt, 100, temperature=0, use_cache=False)
        assert torch.equal(a, b)


def test_cached_sampling_equals_uncached_with_same_seed():
    model = model_for("llama")
    prompt = torch.randint(0, 64, (4, 6))
    torch.manual_seed(1)
    a = model.generate(prompt, 40, temperature=1.0, top_k=10, use_cache=True)
    torch.manual_seed(1)
    b = model.generate(prompt, 40, temperature=1.0, top_k=10, use_cache=False)
    assert torch.equal(a, b)


def test_update_returns_everything_so_far():
    c = KVCache(n_layer=2, batch=1, n_kv_head=2, max_len=8, head_dim=4)
    k1, v1 = torch.ones(1, 2, 3, 4), torch.ones(1, 2, 3, 4) * 2
    k, v = c.update(0, k1, v1)
    assert k.shape == (1, 2, 3, 4) and torch.equal(v, v1)
    c.advance(3)
    k, v = c.update(0, torch.full((1, 2, 1, 4), 5.0), torch.zeros(1, 2, 1, 4))
    assert k.shape == (1, 2, 4, 4) and k[0, 0, 3, 0] == 5 and k[0, 0, 0, 0] == 1
    c.reset()
    assert c.pos == 0
    with pytest.raises(AssertionError):
        c.update(0, torch.zeros(1, 2, 9, 4), torch.zeros(1, 2, 9, 4))  # more than max_len


@pytest.mark.parametrize("n_kv_head", [6, 3, 2, 1])
def test_nbytes_formula_and_gqa_shrink(n_kv_head):
    cfg = GPTConfig(n_kv_head=n_kv_head)  # M1 size: 6 layers, 6 heads, head_dim 64, block 256
    cache = GPT(cfg).new_cache(batch=16)
    assert cache.nbytes() == 2 * 6 * 16 * n_kv_head * 256 * 64 * 4  # fp32
    mha = GPT(GPTConfig()).new_cache(batch=16).nbytes()
    assert mha == cache.nbytes() * 6 // n_kv_head  # GQA shrinks the cache by n_head / n_kv_head
