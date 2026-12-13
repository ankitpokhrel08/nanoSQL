"""Track B (Qwen control): prompt format, SQL-only labels, padding. A fake tokenizer keeps this offline and fast."""

import torch

from nanosql.pretrained.qwen import IGNORE, collate, encode_example, pick_shots, prompt_text


class FakeTok:
    """One id per character, eos = 0: enough to check which positions are labelled."""
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_prompt_has_schema_once_and_shots_before_question():
    shots = [{"question": "how many staff?", "sql": "SELECT COUNT(*) FROM employees"}]
    p = prompt_text("t(a, b)", "list t", shots)
    assert p.count("### Schema") == 1
    assert p.index("how many staff?") < p.index("list t")
    assert p.endswith("### Question\nlist t\n### SQL\n")


def test_labels_cover_exactly_the_sql_and_eos():
    tok = FakeTok()
    ids, labels = encode_example(tok, "t(a)", "q?", "SELECT 1")
    counted = [l for l in labels if l != IGNORE]
    assert counted == [ord(c) for c in "SELECT 1"] + [0]
    assert len(ids) == len(labels)
    # the prompt part is exactly prompt_text: same text the model sees at test time
    assert ids[: len(ids) - len(counted)] == [ord(c) for c in prompt_text("t(a)", "q?")]


def test_collate_pads_right_and_ignores_padding():
    a, b = ([1, 2, 3], [IGNORE, 2, 3]), ([4, 5], [IGNORE, 5])
    ids, labels, mask = collate([a, b], pad_id=9, device="cpu")
    assert ids.tolist() == [[1, 2, 3], [4, 5, 9]]
    assert labels.tolist() == [[IGNORE, 2, 3], [IGNORE, 5, IGNORE]]
    assert mask.tolist() == [[1, 1, 1], [1, 1, 0]]


def test_shots_come_from_different_levels():
    rows = [{"question": f"q{i}", "sql": "S", "level": 1 + i % 4} for i in range(40)]
    assert sorted(s["level"] for s in pick_shots(rows, 3)) == [1, 2, 3]


def test_first_statement_reads_multiline_sql():
    from nanosql.pretrained.prompt import first_statement

    assert first_statement("SELECT name\nFROM singer\nORDER BY age DESC;\nThis query lists...") == \
        "SELECT name FROM singer ORDER BY age DESC"
    assert first_statement("```sql\nSELECT COUNT(*)\nFROM singer;\n```") == "SELECT COUNT(*) FROM singer"
    assert first_statement("SELECT a FROM t\n\n### Question\nnext") == "SELECT a FROM t"
    assert first_statement("-- count them\nSELECT 1") == "SELECT 1"
    assert first_statement("SELECT count(*) FROM singer") == "SELECT count(*) FROM singer"  # one-line answers unchanged
