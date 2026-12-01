"""Build the bursty corpus variant from the M1 corpus (run scripts/build_data.py first).

    python scripts/build_bursty.py              # -> artifacts/data/sql_corpus_bursty/{train,val}.txt
"""

import argparse
import json

from nanosql.data.bursty import make_bursty_docs, write_docs
from nanosql.paths import CORPUS_DIR, DATA_DIR

OUT = DATA_DIR / "sql_corpus_bursty"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.3, help="share of documents that are bursty")
    ap.add_argument("--city-share", type=float, default=0.5, help="share of bursty docs grouped by city")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for split, seed in (("train", args.seed), ("val", args.seed + 1)):
        queries = (CORPUS_DIR / f"{split}.txt").read_text().splitlines()
        docs, stats = make_bursty_docs(queries, args.frac, args.city_share, seed=seed)
        write_docs(docs, OUT / f"{split}.txt")
        print(f"{split}: {json.dumps(stats)}")
    example = next(d for d in docs if "\n" in d)
    print(f"\nexample bursty doc:\n{example}\nwrote {OUT}")


if __name__ == "__main__":
    main()
