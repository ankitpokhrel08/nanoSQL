"""How often does a *fresh* draw from the generator already exist verbatim in train.txt?

This is the baseline for the model's "memorized" rate: a model that samples perfectly from the data distribution
would copy train queries this often by pure chance (short level-1 queries have few possible values).

    python scripts/copy_baseline.py --n 1000      # -> artifacts/experiments/copy_baseline/copy_baseline.json
"""

import argparse
import json
from collections import Counter

from nanosql.data.sql_generator import generate
from nanosql.evaluation.sql_validity import classify_level, load_train_set
from nanosql.paths import ARTIFACTS

OUT = ARTIFACTS / "experiments" / "copy_baseline"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345, help="any seed other than the corpus seed (0)")
    args = ap.parse_args()

    train_set = load_train_set()
    tr, va, _ = generate(args.n, seed=args.seed, show_progress=False)
    fresh = tr + va  # the full distribution, including query shapes that only ever land in val
    hits = [q for q in fresh if q in train_set]
    lv_all, lv_hit = Counter(map(classify_level, fresh)), Counter(map(classify_level, hits))
    res = {"n": len(fresh), "in_train_rate": len(hits) / len(fresh),
           "per_level": {k: {"n": lv_all[k], "in_train_rate": lv_hit[k] / max(lv_all[k], 1)} for k in (1, 2, 3, 4)},
           "examples": hits[:10]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "copy_baseline.json").write_text(json.dumps(res, indent=2))
    print(f"{len(hits)}/{len(fresh)} = {100 * res['in_train_rate']:.1f}% of fresh generator queries are in train.txt")
    for k, v in res["per_level"].items():
        print(f"  L{k}  n={v['n']:4d}  {100 * v['in_train_rate']:5.1f}%")


if __name__ == "__main__":
    main()
