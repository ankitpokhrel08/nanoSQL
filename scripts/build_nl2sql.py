"""Build the (question, SQL) dataset for M3 (run scripts/build_data.py first: it builds shop.db).

    python scripts/build_nl2sql.py      # -> artifacts/data/nl2sql/{train,val,test_phrasing,test_template}.jsonl

Also writes bpe_text.txt: the formatted training examples (schema + question + SQL), for tokenizer training.
"""

import argparse
import collections
import json
import sqlite3

from nanosql.data.nl2sql import format_example, generate_pairs, schema_text, split_pairs
from nanosql.paths import DATA_DIR, DB_PATH

OUT = DATA_DIR / "nl2sql"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--per-template", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pairs = generate_pairs(args.n, args.seed, DB_PATH, per_template=args.per_template)
    splits = split_pairs(pairs, seed=args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    schema = schema_text(sqlite3.connect(DB_PATH))
    (OUT / "schema.txt").write_text(schema + "\n")
    (OUT / "bpe_text.txt").write_text("<|endoftext|>".join(
        format_example(schema, r["question"], r["sql"]).removesuffix("<|endoftext|>") for r in splits["train"]))

    stats = {name: {"n": len(rows), "levels": dict(sorted(collections.Counter(r["level"] for r in rows).items())),
                    "templates": len({r["template"] for r in rows})} for name, rows in splits.items()}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    for name, s in stats.items():
        print(f"{name:14s} {s['n']:7,} pairs | {s['templates']} templates | levels {s['levels']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
