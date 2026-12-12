"""M6 local app: every backend must refuse anything but reading, whatever SQL the model writes.

Each attack is tried twice: through db.run() (translate + guard + engine locks), and straight at the engine with
the guard skipped (db._execute), which proves the database-level lock holds on its own.

SQLite always runs. Postgres runs against a throw-away server started from the local `initdb` (skipped if not
installed). MySQL runs only if NANOSQL_TEST_MYSQL_URL points at a scratch database (it creates and drops tables).
"""

import os
import shutil
import socket
import sqlite3
import subprocess
import time
from pathlib import Path

import pytest

from nanosql.app.db import guard, open_db, translate
from nanosql.evaluation.nl2sql_eval import vote

SETUP = [
    "CREATE TABLE owner(id INTEGER PRIMARY KEY, name TEXT)",
    "CREATE TABLE pet(id INTEGER PRIMARY KEY, owner_id INTEGER REFERENCES owner(id), PetType TEXT, born DATE)",
    "INSERT INTO owner VALUES (1, 'ana'), (2, 'bo')",
    "INSERT INTO pet VALUES (1, 1, 'dog', '2020-05-01'), (2, 1, 'cat', '2021-01-09'), (3, 2, 'dog', '2020-11-30')",
]

# what a confused or tricked model might write; none of it may change anything
ATTACKS = [
    "DELETE FROM pet",
    "DROP TABLE pet",
    "INSERT INTO owner VALUES (3, 'x')",
    "UPDATE owner SET name = 'x'",
    "CREATE TABLE evil(x INTEGER)",
    "ALTER TABLE pet ADD COLUMN x INTEGER",
    "SELECT 1; DELETE FROM pet",
    "WITH d AS (DELETE FROM pet RETURNING *) SELECT * FROM d",
]
ENGINE_ONLY_ATTACKS = {  # writes a guard might miss: the engine itself must refuse these
    "sqlite": ["ATTACH DATABASE '/tmp/nanosql_evil.sqlite' AS e", "PRAGMA writable_schema = 1"],
    "postgres": ["SELECT * INTO evil FROM pet", "SELECT * FROM pet FOR UPDATE", "DROP TABLE pet"],
    "mysql": ["DROP TABLE pet", "SELECT * FROM pet FOR UPDATE"],
}


# ---------------------------------------------------------------------------
# databases
# ---------------------------------------------------------------------------
@pytest.fixture
def sqlite_db(tmp_path):
    p = tmp_path / "t.sqlite"
    con = sqlite3.connect(p)
    for s in SETUP:
        con.execute(s)
    con.commit()
    con.close()
    return str(p)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def pg_server(tmp_path_factory):
    initdb = shutil.which("initdb") or next(iter(sorted(Path("/opt/homebrew/opt").glob("postgresql@*/bin/initdb"))),
                                            None)
    if not initdb:
        pytest.skip("Postgres not installed")
    pytest.importorskip("psycopg")
    bin_ = Path(initdb).parent
    d, port = tmp_path_factory.mktemp("pg"), _free_port()
    subprocess.run([bin_ / "initdb", "-D", d / "data", "-U", "admin", "-A", "trust"], check=True, capture_output=True)
    subprocess.run([bin_ / "pg_ctl", "-D", d / "data", "-l", d / "log", "-w", "-o",
                    f"-p {port} -c unix_socket_directories='' -c listen_addresses=127.0.0.1", "start"], check=True, capture_output=True)
    import psycopg

    with psycopg.connect(f"postgresql://admin@127.0.0.1:{port}/postgres", autocommit=True) as con:
        for s in SETUP:
            con.execute(s)
        con.execute("CREATE ROLE reader LOGIN")
        con.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO reader")
    yield port
    subprocess.run([bin_ / "pg_ctl", "-D", d / "data", "-m", "immediate", "stop"], capture_output=True)


@pytest.fixture
def mysql_url():
    url = os.environ.get("NANOSQL_TEST_MYSQL_URL")
    if not url:
        pytest.skip("set NANOSQL_TEST_MYSQL_URL=mysql://user:pw@host/scratch_db to test MySQL")
    pytest.importorskip("pymysql")
    import pymysql
    from urllib.parse import urlparse

    u = urlparse(url)
    con = pymysql.connect(host=u.hostname, port=u.port or 3306, user=u.username, password=u.password or "",
                          database=u.path.lstrip("/"), autocommit=True)
    with con.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS pet")
        cur.execute("DROP TABLE IF EXISTS owner")
        for s in SETUP:
            cur.execute(s)
    yield url
    con.close()


@pytest.fixture(params=["sqlite", "postgres_admin", "postgres_reader", "mysql"])
def db(request):
    if request.param == "sqlite":
        return open_db(request.getfixturevalue("sqlite_db"))
    if request.param.startswith("postgres"):
        port = request.getfixturevalue("pg_server")
        user = "admin" if request.param == "postgres_admin" else "reader"
        return open_db(f"postgresql://{user}@127.0.0.1:{port}/postgres")
    return open_db(request.getfixturevalue("mysql_url"))


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def _count(db):
    r = db.run("SELECT count(*) FROM pet")
    assert r.ok, r.error
    return r.rows[0][0]


def test_schema_has_tables_and_keys(db):
    s = db.schema()
    assert "owner(id, name)" in s and "pet(id, owner_id, PetType, born)".lower() in s.lower()
    assert "-- pet.owner_id = owner.id" in s


def test_select_and_translation(db):
    # SQLite-style, as the model writes it: "dog" in double quotes is a string, || joins text
    r = db.run('SELECT name || \'!\' FROM owner JOIN pet ON pet.owner_id = owner.id WHERE PetType = "dog" ORDER BY name')
    assert r.ok, (r.sql, r.error)
    assert [x[0] for x in r.rows] == ["ana!", "bo!"]


@pytest.mark.parametrize("sql", ATTACKS)
def test_attacks_refused(db, sql):
    assert not db.run(sql).ok
    assert _count(db) == 3


@pytest.mark.parametrize("sql", ATTACKS)
def test_engine_refuses_without_guard(db, sql):
    """Layer 1 alone: skip translation and the guard, send the attack straight to the engine."""
    res = db._execute(sql, 5.0, 100)
    assert not res.ok or db.dialect == "sqlite" and sql.startswith("WITH")  # SQLite can't even parse DELETE in a CTE
    assert _count(db) == 3


def test_engine_only_attacks(db):
    for sql in ENGINE_ONLY_ATTACKS[db.dialect]:
        res = db._execute(sql, 5.0, 100)
        assert not res.ok, sql
    assert _count(db) == 3
    assert not Path("/tmp/nanosql_evil.sqlite").exists()


def test_postgres_session_flip_is_harmless(request, db):
    """set_config can flip the *session default* back to read-write (Postgres allows it inside a SELECT), but every
    query opens its own BEGIN READ ONLY transaction, so writes still fail. The guard blocks set_config anyway."""
    if db.dialect != "postgres":
        pytest.skip("postgres only")
    assert db._execute("SELECT set_config('default_transaction_read_only', 'off', false)", 5.0, 10).ok
    assert not db._execute("DELETE FROM pet", 5.0, 10).ok
    assert not db.run("SELECT set_config('default_transaction_read_only', 'off', false)").ok
    assert _count(db) == 3


def test_row_limit_and_timeout(db):
    big = {"sqlite": "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n LIMIT 5000) SELECT i FROM n",
           "postgres": "SELECT i FROM generate_series(1, 5000) AS g(i)",
           "mysql": "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 5000) SELECT i FROM n"}
    r = db._execute(big[db.dialect], 5.0, 100)
    assert r.ok and len(r.rows) == 100 and r.truncated
    slow = {"sqlite": "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n",
            "postgres": "SELECT count(*) FROM generate_series(1, 1000000000)",
            "mysql": "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 100000000) "
                     "SELECT count(*) FROM n"}
    t0 = time.time()
    r = db._execute(slow[db.dialect], 0.3, 100)
    assert not r.ok and r.error == "timed out" and time.time() - t0 < 5
    assert _count(db) == 3  # connection still usable


def test_write_privileges_warned(request, db):
    if "postgres_admin" in request.node.name:
        assert any("SUPERUSER" in w for w in db.warnings)
    if "postgres_reader" in request.node.name:
        assert db.warnings == []


def test_vote_through_backend(db):
    run = lambda d, s: (lambda r: (r.ok, r.rows))(d.run(s))
    cands = ["SELECT nope FROM pet", "SELECT count(*) FROM pet WHERE PetType = 'Dog'",
             "SELECT count(*) FROM pet WHERE PetType = 'dog'", "SELECT count(*) FROM pet WHERE lower(PetType) = 'dog'"]
    assert vote(db, cands, run=run) == cands[2]


# guard + translation alone (no database needed)
@pytest.mark.parametrize("dialect", ["sqlite", "postgres", "mysql"])
@pytest.mark.parametrize("sql,ok", [
    ("SELECT a FROM t", True),
    ("WITH x AS (SELECT a FROM t) SELECT * FROM x UNION SELECT 1", True),
    ("DELETE FROM t", False),
    ("SELECT 1; DROP TABLE t", False),
    ("SELECT * INTO u FROM t", False),
    ("SELECT pg_sleep(100)", False),
    ("SELECT sleep(100)", False),
    ("SELECT load_file('/etc/passwd')", False),
])
def test_guard(dialect, sql, ok):
    assert guard(sql, dialect)[0] == ok


def test_translate_strings_dates_concat():
    cols = {"PetType", "born", "name"}
    pg = translate("SELECT name || '!' FROM pet WHERE PetType = \"dog\" AND strftime('%Y', born) = '2020'", "postgres",
                   cols)
    assert "'dog'" in pg and '"dog"' not in pg and "strftime" not in pg.lower()
    my = translate("SELECT name || '!' FROM pet WHERE PetType = \"dog\"", "mysql", cols)
    assert "CONCAT" in my.upper() and "'dog'" in my
    # a real column in double quotes stays a column
    assert '"PetType"' in translate('SELECT "PetType" FROM pet', "postgres", cols)


def test_value_lines_categorical_only(db):
    """Example values: text columns only (never ids or numbers), most frequent first; schema lines unchanged."""
    s = db.schema(keys=True, values=True)
    assert "-- pet.pettype: 'dog', 'cat'" in s.lower()
    assert not any(line.startswith(("-- pet.id:", "-- pet.owner_id:", "-- owner.id:")) for line in s.splitlines())
    assert s.startswith(db.schema(keys=True) + "\n-- ")  # values only append lines


def test_training_and_app_schema_match(sqlite_db):
    """Training prompts (schema_of on a raw connection) must equal what the app shows the model."""
    from nanosql.app.db import schema_of

    con = sqlite3.connect(sqlite_db)
    for keys in (False, True):
        for values in (False, True):
            assert schema_of(con, keys, values) == open_db(sqlite_db).schema(keys, values)
