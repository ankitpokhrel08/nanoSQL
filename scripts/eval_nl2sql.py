"""Evaluate a question -> SQL checkpoint on every split (M3).

    python scripts/eval_nl2sql.py <ckpt> [--n 1000]        # -> <run>/eval/nl2sql.json

Splits: val, test_phrasing, test_template (artifacts/data/nl2sql/*.jsonl, a fixed random sample of --n each) and
test_human (data/human_test/questions.tsv, Ankit's questions; rows without gold SQL are skipped) and test_simple
(data/human_test/simple22.tsv, a 22-question spot check). See src/nanosql/data/human_test.py.
"""

import argparse
import json
import random
import sqlite3
from pathlib import Path

from nanosql.data.nl2sql import schema_text
from nanosql.evaluation.nl2sql_eval import evaluate_split
from nanosql.data.human_test import load_human, load_simple
from nanosql.evaluation.sql_validity import connect_readonly
from nanosql.paths import DATA_DIR, DB_PATH
from nanosql.training.pretrain import load_checkpoint

SPLITS = ["val", "test_phrasing", "test_template"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--n", type=int, default=1000, help="examples per generated split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", nargs="+", default=SPLITS + ["test_human", "test_simple"])
    args = ap.parse_args()

    model, tok, _, device = load_checkpoint(args.ckpt)
    con = connect_readonly()
    schema = schema_text(sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True))
    results = {}
    for split in args.splits:
        if split in ("test_human", "test_simple"):
            rows = load_human() if split == "test_human" else load_simple()
            if not rows:
                print(f"{split}: file missing, skipped")
                continue
        else:
            rows = [json.loads(l) for l in (DATA_DIR / "nl2sql" / f"{split}.jsonl").read_text().splitlines()]
            rows = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
        m = evaluate_split(model, tok, device, con, rows, schema)
        results[split] = m
        lv = "  ".join(f"L{k} {100 * v['exec_acc']:.0f}%" for k, v in m["by_level"].items())
        print(f"{split:14s} n={m['n']:5d}  exec {100 * m['exec_acc']:5.1f}%  exact {100 * m['exact_match']:5.1f}%  "
              f"valid {100 * m['valid']:5.1f}%  | {lv}")
    out = args.ckpt.parent.parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "nl2sql.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **results}, indent=2))  # merge: scoring one split keeps the others
    print(f"wrote {out / 'nl2sql.json'}")


if __name__ == "__main__":
    main()
