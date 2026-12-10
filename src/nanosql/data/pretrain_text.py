"""M4 pretraining text: English (FineWeb-Edu) + SQL (our corpus, Gretel), with leakage filters.

    for text in fineweb_docs(FINEWEB_TOK_FILE, row_groups=range(13)): ...   # streamed over HTTP, nothing on disk
    gretel = gretel_rows()                                                   # 100k rows, ~32 MB parquet
    sql_text(row), qa_text(row)                                              # the two Gretel views
    protected = protected_sql()           # normalised gold SQL that must never appear in pretraining data
    keep, dropped = filter_sql(lines, protected)

Where the English comes from (FineWeb-Edu sample-10BT, 14 parquet files, ~0.73B GPT-2 tokens each, 1000 docs per
row group). The files are random samples of the same data, so they can be split by file with no overlap:
    000, 001   pretraining train text (~1.5B GPT-2 tokens, enough for ~1.2B of ours)
    013        tokenizer sample (first row groups) and the validation shard (last row groups)

Leakage rules (spec section 0): Ankit's 100 questions (H1..H100) and the 22 simple questions are test only. Their
gold SQL, and every test_template query (a query *shape* M3 never trained on), is removed from the SQL text; the
question texts are searched for in every source: a document that contains one verbatim (4+ words, ignoring case and
punctuation) is dropped, even when it is ordinary English ("what is the average salary of nurses in Ohio?").
"""

import json
import re
from pathlib import Path

from nanosql.data.human_test import load_human, load_simple
from nanosql.data.nl2sql import normalise_sql
from nanosql.paths import DATA_DIR

FINEWEB = "datasets/HuggingFaceFW/fineweb-edu/sample/10BT"
FINEWEB_TRAIN_FILES = ["000_00000.parquet", "001_00000.parquet"]
FINEWEB_TOK_FILE = "013_00000.parquet"  # tokenizer sample + validation; never used for training
GRETEL = "datasets/gretelai/synthetic_text_to_sql/synthetic_text_to_sql_train.snappy.parquet"


def _parquet(path: str):
    """Open a Hub parquet file lazily: only the row groups we read are downloaded."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    return pq.ParquetFile(HfFileSystem().open(path if path.startswith("datasets/") else f"{FINEWEB}/{path}"))


def fineweb_docs(file: str, row_groups=None, local_dir: Path | None = None):
    """Yield document texts. `local_dir` reads an already downloaded copy (Kaggle) instead of streaming."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(local_dir / file) if local_dir else _parquet(file)
    for g in row_groups if row_groups is not None else range(f.metadata.num_row_groups):
        yield from f.read_row_group(g, columns=["text"]).column("text").to_pylist()


def num_row_groups(file: str) -> int:
    return _parquet(file).metadata.num_row_groups


def gretel_rows(path: Path | None = None) -> list[dict]:
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path) if path else _parquet(GRETEL)
    return f.read(columns=["sql_prompt", "sql_context", "sql"]).to_pylist()


def sql_text(row: dict) -> str:
    """Gretel as SQL text: the schema (CREATE TABLE + INSERT) then the query."""
    return f"{row['sql_context'].strip()}\n{row['sql'].strip()}"


def qa_text(row: dict) -> str:
    """Gretel as question -> SQL text (plain, no M3 special tokens: those are for fine-tuning)."""
    return f"{row['sql_prompt'].strip()}\n{row['sql'].strip()}"


# ------------------------------------------------------------------------------------------ leakage
def test_questions() -> list[dict]:
    """Ankit's 100 + the 22 simple questions: {id, question, golds}."""
    return [{"id": r["id"], "question": r["question"], "golds": r["alts"]} for r in load_human() + load_simple()]


def protected_sql(nl2sql_dir: Path = DATA_DIR / "nl2sql") -> set[str]:
    """Normalised SQL that must not appear in pretraining text: all gold (and alternative) SQL of the hand-written
    tests, and every test_template query."""
    out = {normalise_sql(g) for q in test_questions() for g in q["golds"]}
    with open(nl2sql_dir / "test_template.jsonl") as f:
        out |= {normalise_sql(json.loads(line)["sql"]) for line in f}
    return out


def filter_sql(queries: list[str], protected: set[str]) -> tuple[list[str], list[str]]:
    """-> (kept, dropped). Compared after normalising whitespace, case and a trailing ';'."""
    kept, dropped = [], []
    for q in queries:
        (dropped if normalise_sql(q) in protected else kept).append(q)
    return kept, dropped


def norm_text(s: str) -> str:
    """Lowercase, punctuation to spaces, single spaces: "How many employees?" -> "how many employees"."""
    return " ".join(re.sub(r"[^\w]+", " ", s.lower()).split())


def question_patterns(questions: list[dict], min_words: int = 4) -> dict[str, str]:
    """{id: " normalised question "}. Questions shorter than `min_words` ("list customers") are skipped: they occur
    naturally in English and say nothing about leakage."""
    return {q["id"]: f" {norm_text(q['question'])} " for q in questions if len(q["question"].split()) >= min_words}


def leaked(text: str, patterns: dict[str, str]) -> list[str]:
    """Ids of the test questions that appear verbatim (after norm_text) inside `text`."""
    t = f" {norm_text(text)} "
    return [qid for qid, q in patterns.items() if q in t]


def drop_leaks(texts, patterns: dict[str, str], hits: dict | None = None) -> list[str]:
    """Keep texts that contain no test question; count the dropped ones per question id in `hits`."""
    kept = []
    for t in texts:
        found = leaked(t, patterns)
        for qid in found:
            if hits is not None:
                hits[qid] = hits.get(qid, 0) + 1
        if not found:
            kept.append(t)
    return kept
