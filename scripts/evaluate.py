"""Sample SQL from a checkpoint and measure validity / novelty on shop.db.

    python scripts/evaluate.py artifacts/runs/pretrain/gpt2_sql/checkpoints/best.pt --n 500
"""

import argparse
import json
from pathlib import Path

import torch

from nanosql.evaluation.sql_validity import (connect_readonly, evaluate, execute, format_report,
                                             load_train_set, sample_queries)
from nanosql.training.pretrain import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model, tok, _, device = load_checkpoint(args.ckpt)
    samples = sample_queries(model, tok, args.n, device, temperature=args.temperature, top_k=args.top_k)
    con = connect_readonly()
    metrics = evaluate(samples, con, load_train_set())
    print(format_report(metrics))

    out = args.ckpt.parent.parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "samples.txt", "w") as f:
        for s in samples:
            ok, _, err = execute(con, s)
            f.write(f"{'OK ' if ok else 'ERR'} {s}" + ("" if ok else f"    -- {err}") + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"wrote {out}/samples.txt, metrics.json")


if __name__ == "__main__":
    main()
