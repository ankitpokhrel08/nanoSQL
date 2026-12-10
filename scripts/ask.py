"""Ask shop.db a question in English; a trained M3 checkpoint writes the SQL, which is then executed.

    python scripts/ask.py --ckpt artifacts/runs/nl2sql/.../best.pt                  # interactive
    python scripts/ask.py --ckpt ... -q "give me top 10 rows of highest salary"     # one question

The prompt holds the full schema, read from shop.db: the model sees exactly what it was trained on.
"""

import argparse
import sqlite3

from nanosql.data.nl2sql import schema_text
from nanosql.evaluation.nl2sql_eval import generate_sql
from nanosql.evaluation.sql_validity import connect_readonly, execute
from nanosql.paths import DB_PATH
from nanosql.training.pretrain import load_checkpoint


def answer(model, tok, device, con, schema: str, question: str, max_rows: int = 15) -> None:
    sql = generate_sql(model, tok, device, schema, [question])[0]
    print(f"SQL: {sql}")
    ok, n, err = execute(con, sql)
    if not ok:
        print(f"  (does not run: {err})")
        return
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchmany(max_rows)
    widths = [max(len(str(c)), *(len(str(r[i])) for r in rows)) if rows else len(str(c)) for i, c in enumerate(cols)]
    print("  " + " | ".join(str(c).ljust(w) for c, w in zip(cols, widths)))
    print("  " + "-+-".join("-" * w for w in widths))
    for r in rows:
        print("  " + " | ".join(str(v).ljust(w) for v, w in zip(r, widths)))
    print(f"  ({n} row{'s' if n != 1 else ''}{', first ' + str(max_rows) + ' shown' if n > max_rows else ''})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("-q", "--question", default=None)
    args = ap.parse_args()
    model, tok, _, device = load_checkpoint(args.ckpt)
    con = connect_readonly()
    schema = schema_text(sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True))
    if args.question:
        answer(model, tok, device, con, schema, args.question)
        return
    print("ask a question about shop.db (customers, products, orders, staff ...); empty line or :q to quit")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q == ":q":
            break
        answer(model, tok, device, con, schema, q)


if __name__ == "__main__":
    main()
