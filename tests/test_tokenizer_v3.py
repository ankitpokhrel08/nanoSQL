"""M4 step 2: the fast BPE trainer learns the same merges as the simple one; the HF engine encodes like ours."""

import pytest

from nanosql.data.nl2sql import SPECIALS
from nanosql.tokenizer.bpe import BPETokenizer
from nanosql.tokenizer.fast import bytes_to_unicode, to_hf

TEXT = ("SELECT name, salary FROM employees WHERE salary > 50000 ORDER BY salary DESC LIMIT 5<|endoftext|>"
        "Which department has the highest average salary? The average of 4 and 6 is 5.<|endoftext|>"
        "Students don't always read; they'll learn it anyway... aaaa aaaaa  spaced\n\n\tend 2024-01-05 "
        "café, naïve, 日本語, 🙂 emoji<|endoftext|>") * 30


@pytest.fixture(scope="module")
def tok():
    t = BPETokenizer()
    t.train(TEXT, 420, special_tokens=SPECIALS)
    return t


def test_fast_trainer_learns_the_same_merges_in_the_same_order():
    a, b = BPETokenizer(), BPETokenizer()
    a.train(TEXT, 420, special_tokens=SPECIALS, fast=False)
    b.train(TEXT, 420, special_tokens=SPECIALS, fast=True)
    assert list(a.merges.items()) == list(b.merges.items())
    assert a.special_tokens == b.special_tokens


def test_trainers_stop_at_the_same_point_when_pairs_run_out():
    a, b = BPETokenizer(), BPETokenizer()
    a.train("abab abab", 400, fast=False)
    b.train("abab abab", 400, fast=True)
    assert a.merges == b.merges and len(a.merges) < 400 - 256


def test_byte_alphabet_is_a_bijection():
    m = bytes_to_unicode()
    assert sorted(m) == list(range(256)) and len(set(m.values())) == 256
    assert m[ord("A")] == "A" and m[ord(" ")] == "Ġ"


@pytest.mark.parametrize("s", [
    "SELECT name FROM t<|endoftext|><|sql|>x", "  leading and trailing  ", "a\n\n  b\t\r\nc",
    "they'll it's we've", "€100 or ¥5", "日本語 🙂", "<|question|>how many?<|sql|>SELECT 1<|endoftext|>", "",
])
def test_hf_engine_gives_identical_ids(tok, s):
    assert to_hf(tok).encode(s).ids == tok.encode(s)


def test_hf_engine_decodes_back(tok):
    s = "Which department has the highest average salary? 日本"
    assert to_hf(tok).decode(tok.encode(s)) == s
