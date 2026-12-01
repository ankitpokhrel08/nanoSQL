"""Build everything the experiments need: toy DB + synthetic SQL corpus (deterministic).

    python scripts/build_data.py                   # shop.db + 200k-query corpus
    python scripts/build_data.py --n 20000         # smaller corpus
    python scripts/build_data.py --shakespeare     # also download Tiny Shakespeare (smoke test)
"""

import argparse

from nanosql.data import shakespeare, shop_db, sql_generator
from nanosql.paths import CORPUS_DIR, DB_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000, help="unique valid queries to generate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--db-seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--shakespeare", action="store_true")
    args = ap.parse_args()

    shop_db.build(DB_PATH, args.db_seed)
    print(f"{DB_PATH}: " + ", ".join(f"{t} {n}" for t, n in shop_db.table_counts(DB_PATH).items()))

    train, val, stats = sql_generator.generate(args.n, args.seed, DB_PATH, args.val_frac)
    sql_generator.write_corpus(train, val, CORPUS_DIR, args.seed)
    print(sql_generator.format_stats(stats))
    print(f"wrote {CORPUS_DIR}/train.txt, val.txt")

    if args.shakespeare:
        print(f"wrote {shakespeare.download()}")


if __name__ == "__main__":
    main()
