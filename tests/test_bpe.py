"""Checklist for tokenizer/bpe.py."""

import pytest

from nanosql.tokenizer.bpe import BPETokenizer

SQL = (
    "SELECT c.name, COUNT(*) FROM customers c JOIN orders o ON c.id = o.customer_id "
    "WHERE o.status = 'shipped' AND o.order_date >= '2024-01-01' GROUP BY c.name HAVING COUNT(*) > 3\n"
)
TRAIN_TEXT = SQL * 20 + "SELECT name FROM products WHERE price <= 1500<|endoftext|>" * 10


@pytest.fixture(scope="module")
def tok():
    t = BPETokenizer()
    t.train(TRAIN_TEXT, vocab_size=300)
    return t


def test_first_merge_toy():
    # chunks: "hug" " hugs" " pug" " pugs" " bun" -> ('u','g') appears 4 times, more than any other pair
    t = BPETokenizer()
    t.train("hug hugs pug pugs bun", vocab_size=256 + 1 + 1)  # 1 merge + <|endoftext|>
    assert list(t.merges) == [(ord("u"), ord("g"))]
    assert t.merges[(ord("u"), ord("g"))] == 256
    assert t.vocab[256] == b"ug"


def test_vocab_size_and_special(tok):
    assert tok.vocab_size == 300
    assert tok.eot_id == 299  # specials come after all merges
    assert tok.encode("<|endoftext|>") == [tok.eot_id]


@pytest.mark.parametrize("s", [
    SQL,
    "SELECT name FROM products WHERE price <= 1500<|endoftext|>SELECT 1",
    "The quick brown fox jumps over the lazy dog.",
    "नमस्ते, म नेपाली हुँ। काठमाडौं",  # Devanagari: multi-byte UTF-8
    "emoji 🚀🔥 and 中文 too",
    "   leading spaces\n\n\ttabs  and  double  spaces   ",
    "",
])
def test_roundtrip(tok, s):
    assert tok.decode(tok.encode(s)) == s


def test_compresses_sql(tok):
    ids = tok.encode(SQL)
    assert len(ids) < len(SQL.encode("utf-8")) / 1.5  # only 43 merges, but trained on this text


def test_merges_dont_cross_categories(tok):
    # GPT-2 regex: a token never mixes letters with digits/punctuation (leading space allowed)
    for i in range(256, 256 + len(tok.merges)):
        s = tok.vocab[i].decode("utf-8", errors="ignore").lstrip(" ")
        # GPT-2 quirk: contractions ('s 'd 'm 't 'll 've 're) are their own chunk, so in SQL
        # 'shipped' splits as 's + hipped + '. Those are the only allowed mixed tokens.
        if not s or s in {"'s", "'d", "'m", "'t", "'ll", "'ve", "'re"}:
            continue
        kinds = {("L" if ch.isalpha() else "N" if ch.isdigit() else "P") for ch in s if not ch.isspace()}
        assert len(kinds) <= 1, f"token {i} = {tok.vocab[i]!r} crosses categories"


def test_deterministic():
    a, b = BPETokenizer(), BPETokenizer()
    a.train(TRAIN_TEXT, 280)
    b.train(TRAIN_TEXT, 280)
    assert a.merges == b.merges


def test_save_load(tok, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(p)
    t2 = BPETokenizer.load(p)
    assert t2.merges == tok.merges
    assert t2.special_tokens == tok.special_tokens
    assert t2.encode(SQL) == tok.encode(SQL)
