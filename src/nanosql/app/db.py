"""Safe, read-only access to SQLite, Postgres and MySQL for the local app (M6).

The model's SQL is untrusted text: it can be wrong, and text stored *inside* a database can try to trick it. So we
never rely on the model behaving; every backend makes writing impossible at several independent levels:

    layer                     SQLite                      Postgres                         MySQL
    1 engine: read-only       file opened mode=ro         READ ONLY session + transaction   READ ONLY transaction
    2 statement allow-list    authorizer (SELECT/read)    guard() below                     guard() below
    3 one statement only      sqlite3 refuses several     guard() + one execute()           guard() + no multi-statements
    4 time + row limits       progress handler, fetch N   statement_timeout, fetch N        max_execution_time, fetch N
    5 always undone           (nothing to undo)           ROLLBACK after every query        ROLLBACK after every query
    6 warn on a writable user (file permissions)          privilege check on connect        SHOW GRANTS on connect

Best practice on top (your side): connect as a database user that only has SELECT on the tables the app may see,
ideally on a replica. Then even a perfect DROP DATABASE fails with "permission denied".

The model writes SQLite-style SQL (that is what it was trained on: Spider + shop are SQLite). translate() turns it
into the target dialect with sqlglot: "Dog" -> 'Dog', strftime -> EXTRACT / DATE_FORMAT, || -> CONCAT, ...

    db = open_db("shop.db")                                  # or "postgresql://ro_user@host/db", "mysql://..."
    db.schema()                                              # prompt schema text, the M5 training format
    db.run("SELECT ...")                                     # -> Result(ok, columns, rows, truncated, error)
    db.warnings                                              # e.g. "user can INSERT/UPDATE/DELETE: use a read-only user"
"""

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
@dataclass
class Result:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None
    sql: str | None = None  # the SQL actually sent to the database (after translation)


# ---------------------------------------------------------------------------
# statement guard (layer 2 + 3 for every engine; SQLite also has its authorizer)
# ---------------------------------------------------------------------------
# functions that read files, sleep, lock, or change server state; harmless names stay allowed
BLOCKED_FUNCS = {
    "pg_sleep", "pg_sleep_for", "pg_sleep_until", "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file",
    "lo_import", "lo_export", "lo_get", "dblink", "dblink_exec", "pg_terminate_backend", "pg_cancel_backend",
    "set_config", "pg_reload_conf", "pg_rotate_logfile", "pg_advisory_lock", "pg_advisory_xact_lock", "query_to_xml",
    "sleep", "benchmark", "load_file", "get_lock", "release_lock", "sys_exec", "sys_eval",
    "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer",
}


def guard(sql: str, dialect: str):
    """Parse the SQL and allow only ONE read-only query. Returns (ok, parsed expression or error message).
    Rejects: several statements, anything not SELECT/UNION/INTERSECT/EXCEPT (with or without WITH), SELECT ... INTO
    (creates a table in Postgres / writes a file in MySQL), FOR UPDATE locks, DML/DDL hidden anywhere (e.g. inside
    a CTE), and the BLOCKED_FUNCS above."""
    import sqlglot
    from sqlglot import exp

    try:
        trees = [t for t in sqlglot.parse(sql, read=dialect) if t is not None]
    except sqlglot.errors.ParseError as e:
        return False, f"could not parse: {str(e).splitlines()[0]}"
    if len(trees) != 1:
        return False, "exactly one statement allowed"
    tree = trees[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return False, f"only SELECT queries are allowed (got {tree.key.upper()})"
    bad = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command, exp.Merge,
           exp.TruncateTable, exp.Into, exp.Lock, exp.Set, exp.Transaction, exp.Commit, exp.Rollback)
    for node in tree.walk():
        if isinstance(node, bad):
            return False, f"not allowed in a read-only query: {node.key.upper()}"
        if isinstance(node, (exp.Anonymous, exp.Func)):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in BLOCKED_FUNCS:
                return False, f"function not allowed: {name}"
    return True, tree


def translate(sql: str, dialect: str, columns: set[str]) -> str:
    """SQLite-style SQL (what the model writes) -> `dialect`. SQLite accepts "Dog" as a string when no column is
    called Dog; Postgres would read it as a column name. So a double-quoted, unqualified name that is not a real
    column (case-insensitive) becomes a string literal first, exactly as SQLite would have read it."""
    if dialect == "sqlite":
        return sql
    import sqlglot
    from sqlglot import exp

    tree = sqlglot.parse_one(sql, read="sqlite")
    cols = {c.lower() for c in columns}
    aliases = {a.alias.lower() for a in tree.find_all(exp.Alias)}

    def fix(node):
        if (isinstance(node, exp.Column) and not node.table and node.this.args.get("quoted")
                and node.name.lower() not in cols and node.name.lower() not in aliases):
            return exp.Literal.string(node.name)
        return node

    return tree.transform(fix).sql(dialect=dialect)


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------
def value_lines(tables: dict[str, list[str]], sample, n_rows: int = 2000, max_distinct: int = 20, k: int = 4) -> list[str]:
    """Example values for *categorical* text columns (M6), e.g. `-- sale.payment: 'card', 'cash', 'esewa', 'khalti'`.

    Why: the model never sees the data, so it guesses how values are spelled ('Esewa' vs 'esewa', 'Dog' vs 'dog'),
    a common Spider failure. Only text columns with at most `max_distinct` values in a sample of `n_rows` rows
    count as categorical: names, emails and free text would cost tokens and help little. The k most frequent are
    shown. sample(table, n) -> (columns, rows); reading a sample keeps this cheap on big tables."""
    from collections import Counter

    lines = []
    for t in tables:
        try:
            cols, rows = sample(t, n_rows)
        except Exception:  # a view-like or unreadable table: skip its values, keep the schema
            continue
        for j, c in enumerate(cols):
            vals = [r[j] for r in rows if isinstance(r[j], str) and 0 < len(r[j]) <= 40]
            counts = Counter(vals)
            if not vals or len(counts) > max_distinct or len(counts) == len(vals) > 3:  # all distinct: an id/name
                continue
            shown = ", ".join("'" + v.replace("'", "''") + "'" for v, _ in counts.most_common(k))
            lines.append(f"-- {t}.{c}: {shown}")
    return lines


class Database:
    dialect = "sqlite"
    quote = '"'

    def __init__(self):
        self.warnings: list[str] = []
        self._schema: dict[tuple, str] = {}

    # each backend: tables() -> {table: [cols]}, foreign_keys() -> [(t, col, ref_t, ref_col)], _execute()
    def schema(self, keys: bool = True, values: bool = False) -> str:
        """One line per table, `name(col, ...)`, then `-- t.col = ref.col` foreign keys (M5 training format), then
        optionally `-- t.col: 'a', 'b'` example values (M6, for adapters trained with --values)."""
        if (keys, values) not in self._schema:
            lines = [f"{t}({', '.join(cols)})" for t, cols in self.tables().items()]
            if keys:
                lines += [f"-- {t}.{c} = {rt}.{rc}" for t, c, rt, rc in self.foreign_keys()]
            if values:
                lines += value_lines(self.tables(), self._sample)
            self._schema[(keys, values)] = "\n".join(lines)
        return self._schema[(keys, values)]

    def _sample(self, table: str, n: int):
        q = self.quote
        r = self._execute(f"SELECT * FROM {q}{table.replace(q, q + q)}{q} LIMIT {n}", 10.0, n)
        if not r.ok:
            raise RuntimeError(r.error)
        return r.columns, r.rows

    def columns(self) -> set[str]:
        return {c for cols in self.tables().values() for c in cols}

    def run(self, sql: str, timeout_s: float = 5.0, max_rows: int = 1000, translate_sql: bool = True) -> Result:
        """Translate (model SQL is SQLite-style), guard, then execute under the engine's read-only locks."""
        try:
            target = translate(sql, self.dialect, self.columns()) if translate_sql else sql
        except Exception as e:  # sqlglot can't read it: refuse rather than guess
            return Result(False, error=f"could not translate: {str(e).splitlines()[0]}", sql=sql)
        ok, why = guard(target, self.dialect)
        # SQLite only: sqlglot can't parse every valid SQLite query; there the authorizer (layer 2) is the hard lock
        # anyway, so an unparseable query still runs under it instead of being refused. Postgres/MySQL: refused.
        if not ok and not (self.dialect == "sqlite" and why.startswith("could not parse")):
            return Result(False, error=why, sql=target)
        res = self._execute(target, timeout_s, max_rows)
        res.sql = target
        return res


class SQLiteDB(Database):
    dialect = "sqlite"
    ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}

    def __init__(self, path):
        super().__init__()
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        self.con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False)
        self.con.text_factory = lambda b: b.decode("utf-8", errors="replace")  # old DBs with non-UTF-8 text

    def tables(self):
        return _sqlite_tables(self.con)

    def foreign_keys(self):
        return _sqlite_fks(self.con)

    def _execute(self, sql, timeout_s, max_rows):
        deadline = time.monotonic() + timeout_s
        self.con.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in self.ALLOWED else sqlite3.SQLITE_DENY)
        self.con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            cur = self.con.execute(sql)
            rows = cur.fetchmany(max_rows + 1)
            return Result(True, [d[0] for d in cur.description or []], rows[:max_rows], len(rows) > max_rows)
        except sqlite3.OperationalError as e:
            return Result(False, error="timed out" if "interrupted" in str(e) else str(e))
        except (sqlite3.Error, sqlite3.Warning, ValueError) as e:  # Warning: more than one statement
            return Result(False, error=f"{type(e).__name__}: {e}")
        finally:
            self.con.set_progress_handler(None, 0)
            self.con.set_authorizer(None)


class PostgresDB(Database):
    dialect = "postgres"

    def __init__(self, url: str):
        super().__init__()
        import psycopg

        self.con = psycopg.connect(url, autocommit=False)
        with self.con.cursor() as cur:
            cur.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
            cur.execute("SET default_transaction_read_only = on")
            cur.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user")
            if cur.fetchone()[0]:
                self.warnings.append("connected as a SUPERUSER: use a read-only user (GRANT SELECT only)")
            cur.execute("""SELECT DISTINCT privilege_type FROM information_schema.table_privileges
                           WHERE grantee = current_user AND privilege_type IN ('INSERT','UPDATE','DELETE','TRUNCATE')""")
            writes = sorted(r[0] for r in cur.fetchall())
            if writes:
                self.warnings.append(f"user can {'/'.join(writes)} some tables: use a read-only user (SELECT only)")
        self.con.commit()

    def tables(self):
        if not hasattr(self, "_tables"):
            with self.con.cursor() as cur:
                cur.execute("""SELECT c.table_name, c.column_name FROM information_schema.columns c
                               JOIN information_schema.tables t USING (table_schema, table_name)
                               WHERE c.table_schema = current_schema() AND t.table_type = 'BASE TABLE'
                               ORDER BY c.table_name, c.ordinal_position""")
                self._tables = {}
                for t, c in cur.fetchall():
                    self._tables.setdefault(t, []).append(c)
            self.con.rollback()
        return self._tables

    def foreign_keys(self):
        with self.con.cursor() as cur:
            cur.execute("""SELECT rel.relname, a.attname, ref.relname, af.attname
                           FROM pg_constraint c
                           CROSS JOIN LATERAL unnest(c.conkey, c.confkey) AS k(col, refcol)
                           JOIN pg_class rel ON rel.oid = c.conrelid
                           JOIN pg_class ref ON ref.oid = c.confrelid
                           JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.col
                           JOIN pg_attribute af ON af.attrelid = c.confrelid AND af.attnum = k.refcol
                           WHERE c.contype = 'f' AND c.connamespace = current_schema()::regnamespace
                           ORDER BY 1, 2""")
            out = cur.fetchall()
        self.con.rollback()
        return out

    def _execute(self, sql, timeout_s, max_rows):
        import psycopg

        try:
            with self.con.cursor() as cur:
                cur.execute("BEGIN READ ONLY")
                cur.execute(f"SET LOCAL statement_timeout = {int(timeout_s * 1000)}")
                cur.execute(sql)
                rows = cur.fetchmany(max_rows + 1)
                cols = [d.name for d in cur.description or []]
            return Result(True, cols, [tuple(r) for r in rows[:max_rows]], len(rows) > max_rows)
        except psycopg.errors.QueryCanceled:
            return Result(False, error="timed out")
        except psycopg.Error as e:
            return Result(False, error=f"{type(e).__name__}: {str(e).splitlines()[0]}")
        finally:
            self.con.rollback()  # whatever happened, nothing is kept


class MySQLDB(Database):
    dialect = "mysql"
    quote = "`"

    def __init__(self, url: str):
        super().__init__()
        import pymysql

        u = urlparse(url)
        # pymysql's default client flags do NOT allow several statements in one execute (layer 3)
        self.con = pymysql.connect(host=u.hostname or "localhost", port=u.port or 3306, user=unquote(u.username or ""),
                                   password=unquote(u.password or ""), database=u.path.lstrip("/"), autocommit=False)
        with self.con.cursor() as cur:
            cur.execute("SET SESSION TRANSACTION READ ONLY")
            cur.execute("SHOW GRANTS FOR CURRENT_USER()")
            grants = " ".join(r[0] for r in cur.fetchall()).upper()
        if any(w in grants for w in ("ALL PRIVILEGES", "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE")):
            self.warnings.append("user has write privileges: use a read-only user (GRANT SELECT only)")
        self.con.rollback()

    def tables(self):
        if not hasattr(self, "_tables"):
            with self.con.cursor() as cur:
                cur.execute("""SELECT c.table_name, c.column_name FROM information_schema.columns c
                               JOIN information_schema.tables t
                                 ON t.table_schema = c.table_schema AND t.table_name = c.table_name
                               WHERE c.table_schema = DATABASE() AND t.table_type = 'BASE TABLE'
                               ORDER BY c.table_name, c.ordinal_position""")
                self._tables = {}
                for t, c in cur.fetchall():
                    self._tables.setdefault(t, []).append(c)
            self.con.rollback()
        return self._tables

    def foreign_keys(self):
        with self.con.cursor() as cur:
            cur.execute("""SELECT table_name, column_name, referenced_table_name, referenced_column_name
                           FROM information_schema.key_column_usage
                           WHERE table_schema = DATABASE() AND referenced_table_name IS NOT NULL
                           ORDER BY 1, 2""")
            out = list(cur.fetchall())
        self.con.rollback()
        return out

    def _execute(self, sql, timeout_s, max_rows):
        import pymysql

        try:
            with self.con.cursor() as cur:
                try:  # MySQL: milliseconds; MariaDB: max_statement_time in seconds
                    cur.execute(f"SET SESSION max_execution_time = {int(timeout_s * 1000)}")
                except pymysql.Error:
                    cur.execute(f"SET SESSION max_statement_time = {timeout_s}")
                cur.execute("START TRANSACTION READ ONLY")
                cur.execute(sql)
                rows = cur.fetchmany(max_rows + 1)
                cols = [d[0] for d in cur.description or []]
            return Result(True, cols, [tuple(r) for r in rows[:max_rows]], len(rows) > max_rows)
        except pymysql.err.OperationalError as e:
            timed_out = e.args and e.args[0] in (3024, 1969)  # MySQL / MariaDB "query execution was interrupted"
            return Result(False, error="timed out" if timed_out else f"OperationalError: {e.args[-1]}")
        except pymysql.Error as e:
            return Result(False, error=f"{type(e).__name__}: {e.args[-1] if e.args else e}")
        finally:
            self.con.rollback()


def open_db(target: str | Path) -> Database:
    """A file path or sqlite:///path -> SQLite; postgresql://user:pass@host/db; mysql://user:pass@host/db."""
    t = str(target)
    if t.startswith(("postgres://", "postgresql://")):
        return PostgresDB(t)
    if t.startswith(("mysql://", "mariadb://")):
        return MySQLDB(t)
    return SQLiteDB(t.removeprefix("sqlite:///"))


# ---------------------------------------------------------------------------
# SQLite schema helpers (also used by data/spider.py for training prompts)
# ---------------------------------------------------------------------------
def _sqlite_tables(con) -> dict[str, list[str]]:
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    return {t: [r[1] for r in con.execute('PRAGMA table_info("%s")' % t.replace('"', '""'))] for t in tables}


def _sqlite_fks(con) -> list[tuple]:
    out = []
    for t in _sqlite_tables(con):
        for r in con.execute('PRAGMA foreign_key_list("%s")' % t.replace('"', '""')):
            out.append((t, r[3], r[2], r[4]))
    return out


def schema_of(con: sqlite3.Connection, keys: bool = True, values: bool = False) -> str:
    """Schema text of a plain sqlite3 connection (training data uses this; the app uses Database.schema).
    Must produce exactly what Database.schema produces for the same file: tests check it."""
    tables = _sqlite_tables(con)
    lines = [f"{t}({', '.join(cols)})" for t, cols in tables.items()]
    if keys:
        lines += [f"-- {t}.{c} = {rt}.{rc}" for t, c, rt, rc in _sqlite_fks(con)]
    if values:
        def sample(t, n):
            cur = con.execute('SELECT * FROM "%s" LIMIT %d' % (t.replace('"', '""'), n))
            return [d[0] for d in cur.description], cur.fetchall()

        lines += value_lines(tables, sample)
    return "\n".join(lines)
