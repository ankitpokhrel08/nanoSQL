"""M3 checklist: question generator, splits, tokenizer v2 specials, loss masking, result comparison."""

import random
import sqlite3

import pytest
import torch

from nanosql.data.nl2sql import (SPECIALS, TEMPLATES, Values, add_noise, format_example, format_prompt,
                                 generate_pairs, normalise_sql, schema_text, split_pairs)
from nanosql.data.shop_db import build
from nanosql.evaluation.nl2sql_eval import same_result
from nanosql.tokenizer.bpe import BPETokenizer
from nanosql.training.examples import IGNORE, encode_example, make_batch


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return build(tmp_path_factory.mktemp("db") / "shop.db", seed=42)


@pytest.fixture(scope="module")
def con(db):
    return sqlite3.connect(db)


@pytest.fixture(scope="module")
def pairs(db):
    return generate_pairs(6000, seed=0, db_path=db, per_template=200)


@pytest.fixture(scope="module")
def tok(pairs, con):
    t = BPETokenizer()
    schema = schema_text(con)
    t.train("<|endoftext|>".join(format_example(schema, p["question"], p["sql"]) for p in pairs[:2000]), 600,
            special_tokens=SPECIALS)
    return t


# ------------------------------------------------------------------------------------------ generator
def test_every_template_has_3_to_5_phrasings_and_runs(con):
    V = Values(con)
    rng = random.Random(0)
    for t in TEMPLATES:
        assert 3 <= len(t.q) <= 5, t.id
        for _ in range(15):
            slots, _ = t.sample(rng, V)
            sql = t.sql.format(**slots)
            con.execute(sql).fetchmany(1)  # raises if the SQL is broken
            for q in t.q:
                assert "{" not in q.format(**slots), (t.id, q)  # every slot filled


def test_all_levels_and_templates_covered(pairs):
    assert {p["level"] for p in pairs} == {1, 2, 3, 4}
    assert {p["template"] for p in pairs} == {t.id for t in TEMPLATES}


def test_no_ambiguous_questions(pairs):
    seen = {}
    for p in pairs:
        assert seen.setdefault(p["question"], p["sql"]) == p["sql"]


def test_noise_rate(pairs):
    """10% of questions get one of 5 noise kinds (lower, UPPER, no '?', typo x2). ALL CAPS only comes from
    noise, so it should be about 10% / 5 = 2% of questions."""
    upper = sum(p["question"].isupper() for p in pairs) / len(pairs)
    assert 0.01 < upper < 0.04


def test_noise_rate_when_templates_saturate(db):
    """Templates with few distinct questions must not fill up with noisy variants (dedup happens before noise)."""
    pairs = generate_pairs(4000, seed=1, db_path=db, per_template=400)
    upper = sum(p["question"].isupper() for p in pairs) / len(pairs)
    assert upper < 0.04


def test_add_noise_changes_text():
    rng = random.Random(1)
    q = "Show the five employees with the highest salary?"
    assert all(add_noise(rng, q) != q for _ in range(20))


# ------------------------------------------------------------------------------------------ splits
def test_splits_hold_out_what_they_claim(pairs):
    sp = split_pairs(pairs)
    last = {t.id: len(t.q) - 1 for t in TEMPLATES}
    train = sp["train"] + sp["val"]
    assert not any(p["phrasing"] == last[p["template"]] for p in train), "held-out phrasing leaked into train"
    assert all(p["phrasing"] == last[p["template"]] for p in sp["test_phrasing"])
    held = {p["combo"] for p in sp["test_template"]}
    assert held and not held & {p["combo"] for p in train}, "held-out query shape leaked into train"
    qs = [set(p["question"] for p in sp[k]) for k in sp]
    assert sum(map(len, qs)) == len(set().union(*qs)), "a question appears in two splits"


# ------------------------------------------------------------------------------------------ tokenizer v2
def test_special_tokens_are_single_ids(tok):
    for s in SPECIALS:
        assert tok.encode(s) == [tok.special_tokens[s]]
    assert tok.vocab_size == 600


def test_round_trip(tok, con, pairs):
    text = format_example(schema_text(con), pairs[0]["question"], pairs[0]["sql"])
    assert tok.decode(tok.encode(text)) == text


def test_prompt_and_sql_encode_separately(tok, con, pairs):
    schema = schema_text(con)
    for p in pairs[:50]:
        seq, plen = encode_example(tok, schema, p["question"], p["sql"])
        assert seq == [tok.eot_id] + tok.encode(format_example(schema, p["question"], p["sql"]))
        assert seq[plen - 1] == tok.special_tokens["<|sql|>"]


def test_old_tokenizer_format_still_loads(tmp_path):
    t = BPETokenizer()
    t.train("SELECT name FROM customers<|endoftext|>SELECT 1", 270)
    t.save(tmp_path / "t.json")
    assert BPETokenizer.load(tmp_path / "t.json").special_tokens == {"<|endoftext|>": 269}


# ------------------------------------------------------------------------------------------ loss masking
def test_counted_targets_are_exactly_the_sql(tok, con):
    schema = schema_text(con)
    sql = "SELECT * FROM employees ORDER BY salary DESC LIMIT 10"
    seq, plen = encode_example(tok, schema, "give me top 10 rows of highest salary", sql)
    x, y = make_batch([seq], [plen], tok.eot_id)
    counted = y[0][y[0] != IGNORE].tolist()
    assert counted == tok.encode(sql) + [tok.eot_id]  # SQL tokens + the final <|endoftext|>


def test_question_text_does_not_change_counted_targets(tok, con):
    schema = schema_text(con)
    sql = "SELECT COUNT(*) FROM employees"
    a = encode_example(tok, schema, "how many employees?", sql)
    b = encode_example(tok, schema, "what is the total number of people working here, roughly?", sql)
    x, y = make_batch([a[0], b[0]], [a[1], b[1]], tok.eot_id)
    assert [r[r != IGNORE].tolist() for r in y] == [tok.encode(sql) + [tok.eot_id]] * 2


def test_padding_is_ignored_and_no_mask_counts_everything(tok, con):
    schema = schema_text(con)
    a = encode_example(tok, schema, "how many employees?", "SELECT COUNT(*) FROM employees")
    b = encode_example(tok, schema, "list the IT team", "SELECT e.name FROM employees e")
    x, y = make_batch([a[0], b[0]], [a[1], b[1]], tok.eot_id, mask_prompt=False)
    for r, (seq, _) in enumerate((a, b)):
        assert (y[r] != IGNORE).sum().item() == len(seq) - 1  # every real next-token, no padding
    assert x.shape == y.shape


# ------------------------------------------------------------------------------------------ result comparison
def test_same_result(con):
    gold = "SELECT * FROM employees ORDER BY salary DESC LIMIT 10"
    assert same_result(con, gold, gold) == (True, True)
    assert same_result(con, "SELECT * FROM employees ORDER BY salary DESC LIMIT 9", gold) == (True, False)
    assert same_result(con, "SELECT * FROM employeez", gold) == (False, False)
    # unordered gold: row order doesn't matter
    g2 = "SELECT name FROM departments"
    assert same_result(con, "SELECT name FROM departments ORDER BY name DESC", g2) == (True, True)
    # ordered gold: reversing the order is wrong
    g3 = "SELECT name FROM departments ORDER BY budget DESC"
    assert same_result(con, "SELECT name FROM departments ORDER BY budget ASC", g3) == (True, False)


def test_tie_in_sort_key_is_not_an_error(con):
    """Same sort key, tied rows listed in a different order: both queries are correct."""
    gold = "SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 3"
    top = con.execute("SELECT salary FROM employees ORDER BY salary DESC LIMIT 3").fetchall()
    assert top[1] == top[2], "fixture: positions 2 and 3 tie on salary"
    # a tie-breaker puts the two 297,500 earners the other way round; the gold order is still respected
    pred = "SELECT name, salary FROM employees ORDER BY salary DESC, name ASC LIMIT 3"
    assert con.execute(pred).fetchall() != con.execute(gold).fetchall(), "fixture: tie order must differ"
    assert same_result(con, pred, gold) == (True, True)
    # but sorting by something else is wrong even when the rows happen to match as a set
    other = "SELECT name, salary FROM employees WHERE salary >= 297500 ORDER BY name"
    assert same_result(con, other, gold)[1] is False


def test_normalise_sql():
    assert normalise_sql("select  *\nFROM t WHERE city = 'Kathmandu' ;") == "select * from t where city = 'Kathmandu'"
    assert normalise_sql("SELECT 1 WHERE x = 'IT'") != normalise_sql("SELECT 1 WHERE x = 'it'")
