"""M6 local app: the database side must refuse anything but reading, whatever SQL the model writes."""

import sqlite3

import pytest

from nanosql.app.db import open_db, run_query, schema_of
from nanosql.evaluation.nl2sql_eval import vote


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "t.sqlite"
    con = sqlite3.connect(p)
    con.executescript("""
        CREATE TABLE owner(id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE pet(id INTEGER PRIMARY KEY, owner_id INTEGER REFERENCES owner(id), PetType TEXT);
        INSERT INTO owner VALUES (1, 'ana'), (2, 'bo');
        INSERT INTO pet VALUES (1, 1, 'dog'), (2, 1, 'cat'), (3, 2, 'dog');
    """)
    con.commit()
    con.close()
    return p


def test_schema_has_tables_and_keys(db):
    s = schema_of(open_db(db))
    assert "owner(id, name)" in s and "pet(id, owner_id, PetType)" in s
    assert "-- pet.owner_id = owner.id" in s


def test_select_works(db):
    r = run_query(open_db(db), "SELECT PetType, count(*) FROM pet GROUP BY PetType ORDER BY PetType")
    assert r.ok and r.columns == ["PetType", "count(*)"] and r.rows == [("cat", 1), ("dog", 2)]


@pytest.mark.parametrize("sql", [
    "DELETE FROM pet",
    "DROP TABLE pet",
    "INSERT INTO owner VALUES (3, 'x')",
    "UPDATE owner SET name = 'x'",
    "ATTACH DATABASE '/tmp/evil.sqlite' AS e",
    "PRAGMA writable_schema = 1",
    "SELECT 1; DELETE FROM pet",
])
def test_writes_and_tricks_refused(db, sql):
    con = open_db(db)
    assert not run_query(con, sql).ok
    assert run_query(con, "SELECT count(*) FROM pet").rows == [(3,)]  # nothing changed, connection still usable


def test_row_limit_and_timeout(db):
    con = open_db(db)
    r = run_query(con, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n LIMIT 5000) SELECT i FROM n",
                  max_rows=100)
    assert r.ok and len(r.rows) == 100 and r.truncated
    r = run_query(con, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n",
                  timeout_s=0.2)
    assert not r.ok and r.error == "timed out"


def test_vote_with_app_runner(db):
    con = open_db(db)
    run = lambda c, s: (lambda r: (r.ok, r.rows))(run_query(c, s))
    cands = ["SELECT nope FROM pet", "SELECT count(*) FROM pet WHERE PetType = 'Dog'",
             "SELECT count(*) FROM pet WHERE PetType = 'dog'", "SELECT count(*) FROM pet WHERE lower(PetType) = 'dog'"]
    assert vote(con, cands, run=run) == cands[2]  # 2 agree on 2 rows; the error and the 'Dog' (0) lose
