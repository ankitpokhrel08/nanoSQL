"""Sample SQL from a trained checkpoint and execute it on shop.db.

    python scripts/generate.py                                   # interactive
    python scripts/generate.py --prompt "SELECT c.city" -n 5     # one-shot

Interactive: type the start of a query (or nothing) and the model completes it. Every completion is
run against shop.db (read-only) and the first rows are shown. Commands: :n 5, :t 0.8, :q.
"""

import argparse

import torch

from nanosql.evaluation.sql_validity import connect_readonly
from nanosql.paths import RUNS_DIR
from nanosql.training.pretrain import load_checkpoint

DEFAULT_CKPT = RUNS_DIR / "pretrain" / "gpt2_sql" / "checkpoints" / "best.pt"


def complete(model, tok, device, prefix: str, n: int, temperature: float, top_k: int) -> list[str]:
    ids = [tok.eot_id] + tok.encode(prefix)
    idx = torch.tensor([ids] * n, dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=model.cfg.block_size - len(ids), temperature=temperature,
                         top_k=top_k, stop_token=tok.eot_id)
    results = []
    for row in out[:, 1:].tolist():
        if tok.eot_id in row:
            row = row[: row.index(tok.eot_id)]
        results.append(tok.decode(row).strip())
    return results


def show(con, sql: str, max_rows: int = 5):
    print(f"\n  {sql}")
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        cols = [d[0] for d in cur.description or []]
        print(f"  ✓ {', '.join(cols)}")
        for r in rows[:max_rows]:
            print("    " + " | ".join(map(str, r)))
        if len(rows) > max_rows:
            print("    ...")
        if not rows:
            print("    (no rows)")
    except Exception as e:
        print(f"  ✗ {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--prompt", default=None, help="query prefix; omit for interactive mode")
    ap.add_argument("-n", type=int, default=3, help="completions per prompt")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tok, cfg, device = load_checkpoint(args.ckpt)
    con = connect_readonly()
    print(f"{model.num_params() / 1e6:.1f}M params on {device} | vocab {tok.vocab_size}")

    if args.prompt is not None:
        for sql in complete(model, tok, device, args.prompt, args.n, args.temperature, args.top_k):
            show(con, sql)
        return

    n, temp = args.n, args.temperature
    print("type a query prefix (empty = from scratch) | :n <k> samples | :t <temp> | :q quit")
    while True:
        try:
            line = input("\nsql> ")
        except (EOFError, KeyboardInterrupt):
            break
        if line.strip() == ":q":
            break
        if line.startswith(":n "):
            n = int(line.split()[1]); continue
        if line.startswith(":t "):
            temp = float(line.split()[1]); continue
        for sql in complete(model, tok, device, line, n, temp, args.top_k):
            show(con, sql)


if __name__ == "__main__":
    main()
