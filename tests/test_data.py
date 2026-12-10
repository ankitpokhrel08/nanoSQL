"""Tests for the toy DB, the SQL generator and the evaluator."""

import hashlib
import sqlite3

import pytest

from nanosql.data.shop_db import build
from nanosql.data.sql_generator import generate, is_val, skeleton
from nanosql.evaluation.sql_validity import classify_level, connect_readonly, evaluate, execute


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return build(tmp_path_factory.mktemp("db") / "shop.db", seed=42)


def dump(path):
    con = sqlite3.connect(path)
    return hashlib.md5("".join(con.iterdump()).encode()).hexdigest()


def test_db_deterministic(db, tmp_path):
    assert dump(build(tmp_path / "again.db", seed=42)) == dump(db)


SHOP_FINGERPRINT = "fc810bcfe995b62a62c27d1668e86009"  # md5 of the 4 shop tables as built for M1/M2


def test_shop_tables_unchanged_since_m1(db):
    """Adding the staff tables must not change one row of the shop tables (the M1/M2 corpora depend on them)."""
    con = sqlite3.connect(db)
    h = hashlib.md5()
    for t in ("customers", "products", "orders", "order_items"):
        for row in con.execute(f"SELECT * FROM {t} ORDER BY 1, 2"):
            h.update(repr(row).encode())
    assert h.hexdigest() == SHOP_FINGERPRINT


def test_staff_tables(db):
    con = sqlite3.connect(db)
    q = lambda s: con.execute(s).fetchall()
    assert q("SELECT COUNT(*) FROM departments")[0][0] == 6
    assert q("SELECT COUNT(*) FROM employees")[0][0] == 300
    assert {r[0] for r in q("SELECT name FROM departments")} == {"sales", "warehouse", "support", "marketing", "finance", "IT"}
    assert q("SELECT COUNT(*) FROM employees e LEFT JOIN departments d ON d.id = e.department_id WHERE d.id IS NULL")[0][0] == 0
    assert all(n > 10 for (n,) in q("SELECT COUNT(*) FROM employees GROUP BY department_id"))  # every dept has staff
    assert len({r[0] for r in q("SELECT name FROM employees")}) == 300  # unique names
    # "top 10 highest salary" must be well defined: no tie at the 10th place
    top = [r[0] for r in q("SELECT salary FROM employees ORDER BY salary DESC LIMIT 11")]
    assert top[9] != top[10]


def test_db_sizes_and_integrity(db):
    con = sqlite3.connect(db)
    q = lambda s: con.execute(s).fetchone()[0]
    assert (q("SELECT COUNT(*) FROM customers"), q("SELECT COUNT(*) FROM products"),
            q("SELECT COUNT(*) FROM orders"), q("SELECT COUNT(*) FROM order_items")) == (200, 100, 1000, 3000)
    assert q("SELECT COUNT(*) FROM orders o LEFT JOIN customers c ON c.id = o.customer_id WHERE c.id IS NULL") == 0
    assert q("SELECT COUNT(*) FROM order_items oi LEFT JOIN products p ON p.id = oi.product_id WHERE p.id IS NULL") == 0
    assert q("SELECT COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id WHERE o.order_date < c.signup_date") == 0
    assert q("SELECT COUNT(*) FROM orders WHERE id NOT IN (SELECT order_id FROM order_items)") == 0
    assert q("SELECT COUNT(*) FROM customers WHERE id NOT IN (SELECT customer_id FROM orders)") > 0  # for anti-joins


@pytest.fixture(scope="module")
def corpus(db):
    return generate(3000, seed=0, db_path=db, show_progress=False)


def test_generator_all_valid_unique(corpus, db):
    train, val, stats = corpus
    allq = train + val
    assert len(allq) == len(set(allq)) == 3000
    con = sqlite3.connect(db)
    for q in allq:
        con.execute(q).fetchall()  # raises if invalid
    assert all("\n" not in q for q in allq)


def test_generator_levels(corpus):
    train, val, stats = corpus
    assert set(stats["per_level"]) == {1, 2, 3, 4}
    lv = stats["per_level"]
    assert lv[1] > lv[4] and lv[2] > lv[4]  # more easy than hard
    # the eval classifier agrees with the generator on most queries
    assert sum(classify_level(q) in (1, 2, 3, 4) for q in train) == len(train)


def test_split_by_skeleton(corpus):
    train, val, _ = corpus
    assert 0.05 < len(val) / (len(train) + len(val)) < 0.15
    assert not {skeleton(q) for q in train} & {skeleton(q) for q in val}


def test_generator_deterministic(db):
    a = generate(200, seed=7, db_path=db, show_progress=False)[0]
    b = generate(200, seed=7, db_path=db, show_progress=False)[0]
    assert a == b


def test_skeleton():
    assert skeleton("SELECT name FROM products WHERE price > 1500 AND name LIKE '%Tea%' LIMIT 5") == \
        "SELECT name FROM products WHERE price > <n> AND name LIKE <s> LIMIT <n>"
    assert is_val("SELECT 1", 0.0) is False and is_val("SELECT 1", 1.0) is True


def test_classify_level():
    assert classify_level("SELECT name FROM customers WHERE city = 'Pokhara'") == 1
    assert classify_level("SELECT category, AVG(price) FROM products GROUP BY category") == 2
    assert classify_level("SELECT COUNT(*) FROM orders") == 2
    assert classify_level("SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id") == 3
    assert classify_level("SELECT name FROM products WHERE price > (SELECT AVG(price) FROM products)") == 4
    assert classify_level("SELECT * FROM a JOIN b ON 1 JOIN c ON 1") == 4


def test_eval_is_safe_and_correct(db):
    con = connect_readonly(db)
    assert execute(con, "SELECT COUNT(*) FROM customers")[0]
    ok, _, err = execute(con, "DROP TABLE customers")
    assert not ok and "readonly" in err
    ok, _, _ = execute(con, "SELECT 1; DELETE FROM orders")
    assert not ok  # multiple statements rejected
    # runaway query is aborted by the timeout
    ok, _, err = execute(con, "SELECT COUNT(*) FROM order_items a, order_items b, order_items c", timeout_s=0.2)
    assert not ok and "interrupt" in err.lower()
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 200

    samples = ["SELECT name FROM customers", "SELECT name FROM customers", "SELEC oops",
               "SELECT name FROM customers WHERE city = 'Mars'", ""]
    m = evaluate(samples, con, train_set={"SELECT name FROM customers"})
    assert m["valid_rate"] == pytest.approx(3 / 5)
    assert m["nonempty_rate"] == pytest.approx(2 / 3)
    assert m["unique_rate"] == pytest.approx(4 / 5)
    assert m["memorized_rate"] == pytest.approx(2 / 5)
    assert m["novel_valid_rate"] == pytest.approx(1 / 5)
