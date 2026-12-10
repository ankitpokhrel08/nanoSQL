"""M4 step 1: leakage filters for the pretraining text."""

from nanosql.data.pretrain_text import (drop_leaks, filter_sql, leaked, norm_text, qa_text, question_patterns,
                                        sql_text)

QS = [{"id": "H1", "question": "What is the average salary?"}, {"id": "H2", "question": "list customers"}]


def test_norm_text_ignores_case_and_punctuation():
    assert norm_text("  What is the AVERAGE salary?? ") == "what is the average salary"


def test_question_found_inside_longer_text_only_on_word_boundaries():
    pats = question_patterns(QS)
    assert leaked("Q: what is the average salary of nurses in Ohio?", pats) == ["H1"]
    assert leaked("what is the average salaryman pay", pats) == []  # "salaryman" is not "salary"


def test_short_questions_are_not_patterns():
    """'list customers' (2 words) is ordinary English; it isn't searched for."""
    assert set(question_patterns(QS)) == {"H1"}


def test_drop_leaks_counts_hits():
    hits = {}
    kept = drop_leaks(["fine text", "What is the average salary? 50k.", "more"], question_patterns(QS), hits)
    assert kept == ["fine text", "more"] and hits == {"H1": 1}


def test_filter_sql_normalises_before_comparing():
    protected = {"select count(*) from orders"}
    kept, dropped = filter_sql(["SELECT  COUNT(*)\nFROM orders;", "SELECT 1"], protected)
    assert dropped == ["SELECT  COUNT(*)\nFROM orders;"] and kept == ["SELECT 1"]


def test_gretel_views():
    row = {"sql_prompt": "How many? ", "sql_context": "CREATE TABLE t (a INT);", "sql": "SELECT COUNT(*) FROM t;"}
    assert sql_text(row) == "CREATE TABLE t (a INT);\nSELECT COUNT(*) FROM t;"
    assert qa_text(row) == "How many?\nSELECT COUNT(*) FROM t;"
