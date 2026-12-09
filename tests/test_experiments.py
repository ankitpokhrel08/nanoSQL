"""Tests for the GPT-3 experiment pieces: bursty docs, docs tokenization, log-prob scoring, ICL prompts."""

import numpy as np
import torch
import torch.nn.functional as F

from nanosql.data.bursty import CITY_RE, make_bursty_docs
from nanosql.evaluation.icl import PREFIX, build_prompt
from nanosql.evaluation.scoring import score
from nanosql.model.config import GPTConfig
from nanosql.model.gpt import GPT
from nanosql.tokenizer.bpe import BPETokenizer
from nanosql.training.pretrain import tokenize_file

QUERIES = ([f"SELECT name FROM customers WHERE city = '{c}' LIMIT {i}" for i in range(1, 30)
            for c in ("Pokhara", "Dharan")]
           + [f"SELECT COUNT(*) FROM orders WHERE id > {i}" for i in range(200)]
           + [f"SELECT name FROM products WHERE price < {i}" for i in range(200)])


def test_bursty_fraction_and_shared_city():
    docs, stats = make_bursty_docs(QUERIES, frac=0.3, city_share=0.5, seed=0)
    assert abs(stats["bursty_frac"] - 0.3) < 0.02
    multi = [d for d in docs if "\n" in d]
    assert len(multi) == stats["bursty_docs"]
    for d in multi:
        lines = d.split("\n")
        assert 3 <= len(lines) <= 5
        cities = {c for q in lines for c in CITY_RE.findall(q)}
        tables = {q.split(" FROM ")[1].split()[0] for q in lines}
        assert len(cities) == 1 or len(tables) == 1  # city doc: one city; table doc: one table


def test_bursty_uses_every_original_query_once():
    docs, _ = make_bursty_docs(QUERIES, seed=1)
    non_city = [q for d in docs for q in d.split("\n") if not CITY_RE.search(q)]
    assert sorted(non_city) == sorted(q for q in QUERIES if not CITY_RE.search(q))


def make_tok():
    tok = BPETokenizer()
    tok.train("\n".join(QUERIES), vocab_size=300)
    return tok


def test_docs_format_puts_eot_between_documents_only(tmp_path):
    tok = make_tok()
    tok_path = tmp_path / "tok.json"
    tok.save(tok_path)
    f = tmp_path / "train.txt"
    f.write_text("SELECT 1\nSELECT 2\n\nSELECT 3\n")
    ids = list(tokenize_file(f, tok, "docs", tok_path))
    assert ids.count(tok.eot_id) == 3  # eot doc1 eot doc2 eot
    assert tok.decode(ids) == "<|endoftext|>SELECT 1\nSELECT 2<|endoftext|>SELECT 3<|endoftext|>"


def test_score_matches_manual_cross_entropy():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=300, block_size=32, n_layer=2, n_head=2, d_model=32, dropout=0.0)).eval()
    prompt, comp = [5, 6, 7], [8, 9]
    s = score(model, None, "cpu", prompt, comp)
    logits, _ = model(torch.tensor([prompt + comp[:-1]]))
    manual = -F.cross_entropy(logits[0, -2:], torch.tensor(comp), reduction="sum").item()
    assert np.isclose(s["sum"], manual, atol=1e-5)
    assert np.isclose(s["mean"], manual / 2, atol=1e-5)


def test_icl_prompt_layout():
    tok = make_tok()
    p = build_prompt(tok, "Pokhara", 2, "eot")
    assert tok.decode(p) == (f"<|endoftext|>{PREFIX} 'Pokhara'<|endoftext|>{PREFIX} 'Pokhara'<|endoftext|>{PREFIX}")
    assert tok.decode(build_prompt(tok, "Pokhara", 1, "newline")) == f"<|endoftext|>{PREFIX} 'Pokhara'\n{PREFIX}"
    assert tok.decode(build_prompt(tok, "Pokhara", 0)) == f"<|endoftext|>{PREFIX}"
