"""Hand-written test sets (data/human_test/). Every question gets a stable id so per-question results can be joined:

    questions.tsv   Ankit's 200 questions: A1..A100 (SQL exercises), B1..B100 (business questions)
    simple22.tsv    22 simple everyday questions (S1..S22): a spot check only (+-10 points noise at n=22)

Format: question<TAB>gold SQL<TAB>note. Lines without gold SQL are kept (with sql="") so ids never shift.
A gold field may list alternatives separated by " ;; " when the question doesn't fix the columns ("which products
cost more than 5000?" -> *, name, or name + price): a prediction is correct if it matches any of them.
"""

from pathlib import Path

from nanosql.evaluation.sql_validity import classify_level
from nanosql.paths import ROOT

DIR = ROOT / "data" / "human_test"


def load(path: Path, prefixes=("A", "B"), scored_only: bool = True) -> list[dict]:
    rows, part, k = [], None, 0
    for line in Path(path).read_text().splitlines():
        if line.startswith("# --- set "):
            part, k = line.split()[3].rstrip(":"), 0
            continue
        if not line.strip() or line.startswith("#"):
            continue
        if part is None:  # files without set headers (simple22): one set
            part, k = prefixes[0], 0
        k += 1
        q, sql, note = (line.split("\t") + ["", ""])[:3]
        alts = [a.strip() for a in sql.split(" ;; ") if a.strip()]
        row = {"id": f"{part}{k}", "question": q.strip(), "sql": alts[0] if alts else "", "alts": alts,
               "note": note.strip()}
        row["level"] = classify_level(row["sql"]) if row["sql"] else None
        if row["sql"] or not scored_only:
            rows.append(row)
    return rows


def load_human(scored_only: bool = True) -> list[dict]:
    return load(DIR / "questions.tsv", scored_only=scored_only) if (DIR / "questions.tsv").exists() else []


def load_simple() -> list[dict]:
    return load(DIR / "simple22.tsv", prefixes=("S",)) if (DIR / "simple22.tsv").exists() else []
