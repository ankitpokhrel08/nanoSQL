"""M4 step 1: collect the pretraining text sources and check them for test leakage.
Run scripts/build_data.py and scripts/build_nl2sql.py first (SQL corpus, test_template split).

    python scripts/build_pretrain_text.py            # -> artifacts/data/pretrain/

Writes (small files only; the ~1.5B-token FineWeb-Edu training files are streamed in step 3, on Kaggle):
    sql_corpus.txt        our synthetic SQL corpus, one query per line, test SQL removed
    gretel_sql.jsonl      Gretel schema + query            {"text": ...}
    gretel_qa.jsonl       Gretel question + query          {"text": ...}
    fineweb_sample.jsonl  FineWeb-Edu file 013, first row groups: for tokenizer training only
    fineweb_val.jsonl     FineWeb-Edu file 013, last row groups: the English validation shard
    m3_questions.txt      M3 training questions (for the tokenizer sample), minus any equal to a test question
    leakage.json          what was removed and where test questions were found
"""

import argparse
import json

from nanosql.data.pretrain_text import (FINEWEB_TOK_FILE, drop_leaks, filter_sql, fineweb_docs, gretel_rows,
                                        norm_text, normalise_sql, num_row_groups, protected_sql, qa_text,
                                        question_patterns, sql_text,
                                        test_questions)
from nanosql.paths import CORPUS_DIR, DATA_DIR

OUT = DATA_DIR / "pretrain"


def write_jsonl(path, texts):
    with open(path, "w") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-groups", type=int, default=14, help="FineWeb row groups (1000 docs, ~4.6 MB each) "
                                                                    "for the tokenizer sample")
    ap.add_argument("--val-groups", type=int, default=6, help="row groups for the validation shard (~6M tokens)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    protected, questions = protected_sql(), test_questions()
    report = {"protected_sql": len(protected), "test_questions": len(questions)}

    # 1. our SQL corpus (M1/M2), minus any query that is a test answer or a held-out query shape
    corpus = (CORPUS_DIR / "train.txt").read_text().splitlines()
    kept, dropped = filter_sql(corpus, protected)
    (OUT / "sql_corpus.txt").write_text("\n".join(kept) + "\n")
    report["sql_corpus"] = {"in": len(corpus), "kept": len(kept), "dropped": len(dropped), "dropped_examples": dropped[:10]}

    # 2-4. every text source: drop documents that contain a test question (4+ words) verbatim
    pats = question_patterns(questions)

    # 2. Gretel: drop rows whose SQL is protected, whose question equals a test question, or contains one
    rows = gretel_rows()
    test_q = {norm_text(q["question"]) for q in questions}
    ok = [r for r in rows if normalise_sql(r["sql"]) not in protected and norm_text(r["sql_prompt"]) not in test_q]
    hits = {}
    keep_prompts = set(drop_leaks([r["sql_prompt"] for r in ok], pats, hits))
    keep = [r for r in ok if r["sql_prompt"] in keep_prompts]
    report["gretel"] = {"in": len(rows), "dropped_sql_or_equal_question": len(rows) - len(ok),
                        "dropped_containing_question": len(ok) - len(keep), "kept": len(keep), "hits": hits}
    write_jsonl(OUT / "gretel_sql.jsonl", map(sql_text, keep))
    write_jsonl(OUT / "gretel_qa.jsonl", map(qa_text, keep))

    # 3. FineWeb-Edu file 013: tokenizer sample (first groups) and validation (last groups)
    n_groups = num_row_groups(FINEWEB_TOK_FILE)
    hits = {}
    sample = drop_leaks(fineweb_docs(FINEWEB_TOK_FILE, range(args.sample_groups)), pats, hits)
    val = drop_leaks(fineweb_docs(FINEWEB_TOK_FILE, range(n_groups - args.val_groups, n_groups)), pats, hits)
    write_jsonl(OUT / "fineweb_sample.jsonl", sample)
    write_jsonl(OUT / "fineweb_val.jsonl", val)
    report["fineweb"] = {"file": FINEWEB_TOK_FILE, "row_groups": n_groups,
                         "sample": {"docs": len(sample), "mb": sum(map(len, sample)) / 1e6},
                         "val": {"docs": len(val), "mb": sum(map(len, val)) / 1e6}, "dropped_docs_hits": hits}

    # 4. M3 training questions. The fine-tuning data is frozen (M3), so the ones equal to a test question stay
    # there; they are only kept out of the tokenizer sample (m3_questions.txt).
    m3 = [json.loads(line)["question"] for line in open(DATA_DIR / "nl2sql" / "train.jsonl")]
    same = [q for q in m3 if norm_text(q) in test_q]
    (OUT / "m3_questions.txt").write_text("\n".join(q for q in m3 if norm_text(q) not in test_q) + "\n")
    report["m3_train_questions"] = {"n": len(m3), "equal_to_a_test_question": len(same), "test_ids": sorted(
        {q["id"] for q in questions if norm_text(q["question"]) in {norm_text(x) for x in same}})}

    (OUT / "leakage.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: (v if k != "sql_corpus" else {kk: vv for kk, vv in v.items() if kk != "dropped_examples"})
                      for k, v in report.items()}, indent=2))
    for f in sorted(OUT.iterdir()):
        print(f"{f.stat().st_size / 1e6:8.1f} MB  {f.name}")


if __name__ == "__main__":
    main()
