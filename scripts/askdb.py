"""Ask a SQLite, Postgres or MySQL database a question in English, locally (M6). The model writes SQL; the app
translates it to the database's dialect and runs it read-only (see src/nanosql/app/db.py for the safety layers).

    python scripts/askdb.py --db path/to/my.sqlite --adapter artifacts/runs/anyschema/coder15_rl/adapter   # interactive
    python scripts/askdb.py --db postgresql://readonly_user:pw@localhost/mydb --adapter ...
    python scripts/askdb.py --db my.sqlite --adapter ... -q "how many orders were placed in 2024?"
    python scripts/askdb.py --db my.sqlite --adapter ... --vote 8      # slower, more accurate (execution voting)

Always shows the SQL it ran: the answer is only as good as that query, so read it.
"""

import argparse

from nanosql.app.db import open_db
from nanosql.app.engine import Engine


def show(ans, max_rows: int = 20) -> None:
    print(f"SQL: {ans.sql}")
    r = ans.result
    if not r.ok:
        print(f"  (does not run: {r.error})")
        return
    rows = r.rows[:max_rows]
    cells = [[str(v) for v in row] for row in rows]
    widths = [max([len(c)] + [len(x[i]) for x in cells]) for i, c in enumerate(r.columns)]
    print("  " + " | ".join(c.ljust(w) for c, w in zip(r.columns, widths)))
    print("  " + "-+-".join("-" * w for w in widths))
    for x in cells:
        print("  " + " | ".join(v.ljust(w) for v, w in zip(x, widths)))
    more = len(r.rows) > max_rows or r.truncated
    print(f"  ({len(r.rows)}{'+' if r.truncated else ''} rows{', first ' + str(max_rows) + ' shown' if more else ''};"
          f" {ans.seconds:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="SQLite file, postgresql://... or mysql://... (always read-only)")
    ap.add_argument("--model", default=None, help="base model (default: the adapter's own base)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir from scripts/anyschema.py train")
    ap.add_argument("--vote", type=int, default=0, help="sample N extra answers and vote by result")
    ap.add_argument("--device", default="auto")
    ap.add_argument("-q", "--question", default=None)
    ap.add_argument("--show-schema", action="store_true")
    args = ap.parse_args()
    db = open_db(args.db)
    for w in db.warnings:
        print(f"WARNING: {w}")
    eng = Engine(args.model, args.adapter, args.device)
    if args.show_schema:
        print(db.schema())
    if args.question:
        show(eng.ask(db, args.question, args.vote))
        return
    print(f"ask {db.dialect} database {args.db.split('@')[-1]} a question; empty line or :q to quit")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q == ":q":
            break
        show(eng.ask(db, q, args.vote))


if __name__ == "__main__":
    main()
