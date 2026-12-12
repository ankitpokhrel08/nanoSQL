"""Safe access to any SQLite database for the local app (M6). The model's SQL is untrusted text, so three locks:

    1. the file is opened read-only (mode=ro): SQLite itself refuses every write
    2. an authorizer allows only reading: SELECT, reading columns, functions, WITH RECURSIVE. Anything else
       (ATTACH another file, PRAGMA, writes) is denied before it runs
    3. a time limit and a row limit: an accidental cross join can't hang the app or fill memory

    con = open_db("my.sqlite")
    schema = schema_of(con, keys=True)          # the prompt's schema text, same format as training (M5)
    res = run_query(con, "SELECT ...")          # -> Result(ok, columns, rows, truncated, error)
"""

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


def open_db(path: str | Path) -> sqlite3.Connection:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")  # tolerate non-UTF-8 text in old databases
    return con


def schema_of(con: sqlite3.Connection, keys: bool = True) -> str:
    """One line per table, `name(col, col, ...)`; keys=True adds foreign keys as `-- t.col = ref.col` lines.
    Exactly the M5 training format (spider.schema_text calls this)."""
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    lines = []
    for t in tables:
        cols = [r[1] for r in con.execute('PRAGMA table_info("%s")' % t.replace('"', '""'))]
        lines.append(f"{t}({', '.join(cols)})")
    if keys:
        for t in tables:
            for r in con.execute('PRAGMA foreign_key_list("%s")' % t.replace('"', '""')):
                lines.append(f"-- {t}.{r[3]} = {r[2]}.{r[4]}")
    return "\n".join(lines)


@dataclass
class Result:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None


def _authorize(action, *_):
    return sqlite3.SQLITE_OK if action in ALLOWED else sqlite3.SQLITE_DENY


def run_query(con: sqlite3.Connection, sql: str, timeout_s: float = 5.0, max_rows: int = 1000) -> Result:
    """Run one read-only statement under the authorizer, a time limit and a row limit."""
    deadline = time.monotonic() + timeout_s
    con.set_authorizer(_authorize)
    con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        return Result(True, [d[0] for d in cur.description or []], rows[:max_rows], len(rows) > max_rows)
    except sqlite3.OperationalError as e:
        msg = "timed out" if "interrupted" in str(e) else str(e)
        return Result(False, error=msg)
    except (sqlite3.Error, sqlite3.Warning, ValueError) as e:  # Warning: more than one statement
        return Result(False, error=f"{type(e).__name__}: {e}")
    finally:
        con.set_progress_handler(None, 0)
        con.set_authorizer(None)
