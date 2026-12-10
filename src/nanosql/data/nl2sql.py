"""(question, SQL) pairs for shop.db: templates with English phrasings, sampled with real values (M3).

Every template is one SQL shape plus 3-5 English phrasings that share its slots:

    sql:  SELECT * FROM {t} ORDER BY {col} DESC LIMIT {n}
    q:    "give me top {n} rows of highest {coln}"  ·  "show the {n} {tn} with the biggest {coln}"  ·  ...

Slots come in pairs: the SQL side ({t} = employees, {col} = salary) and the English side, drawn from synonyms each
time ({tn} = staff / workers / employees, {coln} = salary / pay / wage). Values are real ones read from shop.db, so
most queries return rows. About 10% of questions get noise: a different case, a missing "?", or one typo.

Splits (split_pairs), each testing something different:
    test_template  every pair of some (template, structural slots) combos, e.g. "top-n by budget": new query shape
    test_phrasing  each template's LAST phrasing, never trained on: new wording for a known query shape
    val            random pairs from what is left: ordinary held-out data
    train          the rest
The hand-written test-human set (data/human_test/) is separate and never generated here.
"""

import hashlib
import random
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from nanosql.paths import DB_PATH

SPECIALS = ["<|endoftext|>", "<|schema|>", "<|question|>", "<|sql|>"]
SCHEMA_ORDER = ["customers", "products", "orders", "order_items", "departments", "employees"]


# ---------------------------------------------------------------------------------------------- prompt format
def schema_text(con: sqlite3.Connection, tables=SCHEMA_ORDER) -> str:
    """One compact line per table, read from the database itself: customers(id, name, city, signup_date)."""
    lines = []
    for t in tables:
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
        lines.append(f"{t}({', '.join(cols)})")
    return "\n".join(lines)


def format_prompt(schema: str, question: str) -> str:
    """Everything the model sees before it writes SQL. Training targets start after <|sql|>."""
    return f"<|schema|>{schema}<|question|>{question}<|sql|>"


def format_example(schema: str, question: str, sql: str) -> str:
    return format_prompt(schema, question) + sql + "<|endoftext|>"


# ---------------------------------------------------------------------------------------------- English names
TABLE_NL = {
    "employees": ["employees", "staff", "workers", "people"],
    "customers": ["customers", "clients", "buyers"],
    "products": ["products", "items"],
    "orders": ["orders"],
    "departments": ["departments", "teams"],
    "order_items": ["order items", "order lines"],
}
COL_NL = {
    ("employees", "salary"): ["salary", "pay", "wage"],
    ("employees", "hire_date"): ["hire date", "joining date", "start date"],
    ("employees", "city"): ["city", "location"],
    ("customers", "signup_date"): ["signup date", "join date", "registration date"],
    ("customers", "city"): ["city", "location"],
    ("products", "price"): ["price", "cost"],
    ("products", "category"): ["category", "type"],
    ("orders", "order_date"): ["order date", "date"],
    ("orders", "status"): ["status", "state"],
    ("departments", "budget"): ["budget"],
    ("departments", "city"): ["city", "location"],
    ("order_items", "quantity"): ["quantity", "amount"],
}
NUM = [("employees", "salary"), ("products", "price"), ("departments", "budget"), ("order_items", "quantity")]
NUM_NAMED = NUM[:3]  # tables that also have a `name` column
DATE = [("employees", "hire_date"), ("customers", "signup_date"), ("orders", "order_date")]
CAT = [("employees", "city"), ("customers", "city"), ("products", "category"), ("orders", "status"),
       ("departments", "city")]
NAMED = ["employees", "customers", "products", "departments"]
PERSON = ["employees", "customers"]

# noun phrase for "rows of {t} whose {col} is {v}"
CAT_NP = {
    ("employees", "city"): ["{tn} in {v}", "{tn} based in {v}", "{tn} located in {v}", "{tn} from {v}"],
    ("customers", "city"): ["{tn} from {v}", "{tn} in {v}", "{tn} living in {v}"],
    ("products", "category"): ["{v} {tn}", "{tn} in the {v} category", "{tn} of type {v}"],
    ("orders", "status"): ["{v} {tn}", "{tn} with status {v}", "{tn} that are {v}"],
    ("departments", "city"): ["{tn} in {v}", "{tn} located in {v}"],
}
AGG_NL = {"AVG": ["average", "mean"], "MIN": ["minimum", "lowest", "smallest"],
          "MAX": ["maximum", "highest", "largest"], "SUM": ["total", "sum of"]}
HIGH, LOW = ["highest", "biggest", "largest"], ["lowest", "smallest"]
SMALL_NUMBERS = {1: "one", 2: "two", 3: "three", 5: "five", 10: "ten"}


class Values:
    """Real values from shop.db, so filters usually match rows."""

    def __init__(self, con: sqlite3.Connection):
        q = lambda s: [r[0] for r in con.execute(s)]
        self.cat = {(t, c): q(f"SELECT DISTINCT {c} FROM {t} ORDER BY {c}") for t, c in CAT}
        self.names = {t: q(f"SELECT name FROM {t} ORDER BY id") for t in NAMED}
        self.depts = q("SELECT name FROM departments ORDER BY id")
        self.num = {(t, c): sorted(q(f"SELECT {c} FROM {t}")) for t, c in NUM}
        self.years = {(t, c): q(f"SELECT DISTINCT strftime('%Y', {c}) FROM {t} ORDER BY 1") for t, c in DATE}

    def threshold(self, rng, t, col) -> int:
        """A round number inside the column's real range (between the 10th and 90th percentile)."""
        v = self.num[(t, col)]
        x = v[int(len(v) * rng.uniform(0.1, 0.9))]
        if x < 10:
            return int(x)
        mag = 10 ** (len(str(int(x))) - 2)
        return int(round(x / mag) * mag)


def say_number(rng, x: int) -> str:
    """How a person might write 50000: 50000, 50,000 or 50k (small counts sometimes as words)."""
    if x in SMALL_NUMBERS and rng.random() < 0.25:
        return SMALL_NUMBERS[x]
    if x >= 1000:
        r = rng.random()
        if r < 0.3:
            return f"{x:,}"
        if r < 0.5 and x % 1000 == 0:
            return f"{x // 1000}k"
    return str(x)


pick = lambda rng, xs: rng.choice(xs)


# ---------------------------------------------------------------------------------------------- slot samplers
# each returns (slots, combo): slots fill both the SQL and the English template; combo = the structural choices
# (table, column, aggregate...) that define the query *shape* (used for the test_template split)
def s_table(rng, V, tables=None):
    t = pick(rng, tables or list(TABLE_NL))
    return {"t": t, "tn": pick(rng, TABLE_NL[t])}, (t,)


def s_col(rng, V, pool):
    t, c = pick(rng, pool)
    return {"t": t, "col": c, "tn": pick(rng, TABLE_NL[t]), "coln": pick(rng, COL_NL[(t, c)])}, (t, c)


def s_topn(rng, V, pool=NUM):
    s, combo = s_col(rng, V, pool)
    n = pick(rng, [1, 3, 5, 10, 10, 20])
    s.update(n=n, nn=say_number(rng, n), hi=pick(rng, HIGH), lo=pick(rng, LOW))
    return s, combo


def s_cat(rng, V):
    s, combo = s_col(rng, V, CAT)
    v = pick(rng, V.cat[(s["t"], s["col"])])
    s.update(v=v, np=pick(rng, CAT_NP[(s["t"], s["col"])]).format(tn=s["tn"], v=v))
    return s, combo


def s_numcmp(rng, V):
    s, combo = s_col(rng, V, NUM_NAMED)
    x = V.threshold(rng, s["t"], s["col"])
    s.update(x=x, xn=say_number(rng, x))
    return s, combo


def s_between(rng, V):
    s, combo = s_col(rng, V, NUM_NAMED)
    a, b = sorted([V.threshold(rng, s["t"], s["col"]), V.threshold(rng, s["t"], s["col"])])
    if a == b:
        b = a * 2
    s.update(a=a, b=b, an=say_number(rng, a), bn=say_number(rng, b))
    return s, combo


def s_year(rng, V):
    s, combo = s_col(rng, V, DATE)
    s["y"] = pick(rng, V.years[(s["t"], s["col"])])
    s["verb"] = {"employees": pick(rng, ["hired", "who joined", "who started"]),
                 "customers": pick(rng, ["who signed up", "who registered", "who joined"]),
                 "orders": pick(rng, ["placed", "made"])}[s["t"]]
    return s, combo


def s_name(rng, V, tables=NAMED):
    s, combo = s_table(rng, V, tables)
    s["name"] = pick(rng, V.names[s["t"]])
    s["one"] = {"employees": pick(rng, ["employee", "staff member"]), "customers": pick(rng, ["customer", "client"]),
                "products": pick(rng, ["product", "item"]), "departments": pick(rng, ["department", "team"])}[s["t"]]
    return s, combo


def s_person_part(rng, V):
    s, combo = s_table(rng, V, PERSON)
    first, last = pick(rng, V.names[s["t"]]).split()
    s.update(first=first, last=last)
    return s, combo


def s_agg(rng, V, pool=NUM):
    s, combo = s_col(rng, V, pool)
    agg = pick(rng, list(AGG_NL))
    s.update(agg=agg, aggn=pick(rng, AGG_NL[agg]))
    return s, combo + (agg,)


def s_agg_where(rng, V):
    t, num, cat = pick(rng, [("employees", "salary", "city"), ("products", "price", "category"),
                             ("departments", "budget", "city")])
    agg = pick(rng, list(AGG_NL))
    v = pick(rng, V.cat[(t, cat)])
    tn = pick(rng, TABLE_NL[t])
    return ({"t": t, "col": num, "cat": cat, "v": v, "agg": agg, "aggn": pick(rng, AGG_NL[agg]),
             "coln": pick(rng, COL_NL[(t, num)]), "np": pick(rng, CAT_NP[(t, cat)]).format(tn=tn, v=v)},
            (t, num, cat, agg))


def s_group(rng, V, with_agg=False):
    pairs = [(t, c) for t, c in CAT]
    t, cat = pick(rng, pairs)
    s = {"t": t, "cat": cat, "tn": pick(rng, TABLE_NL[t]), "catn": pick(rng, COL_NL[(t, cat)])}
    combo = (t, cat)
    if with_agg:
        nums = [c for tt, c in NUM if tt == t]
        if not nums:  # this table has no numeric column: fall back to one that does
            return s_group(rng, V, with_agg)
        agg = pick(rng, list(AGG_NL))
        s.update(col=nums[0], coln=pick(rng, COL_NL[(t, nums[0])]), agg=agg, aggn=pick(rng, AGG_NL[agg]))
        combo += (nums[0], agg)
    return s, combo


def s_having(rng, V):
    s, combo = s_group(rng, V)
    s["k"] = pick(rng, [2, 5, 10, 20, 30])
    s["kn"] = say_number(rng, s["k"])
    return s, combo


def s_dept(rng, V):
    d = pick(rng, V.depts)
    return {"dept": d, "en": pick(rng, TABLE_NL["employees"])}, ()


def s_dept_agg(rng, V):
    agg = pick(rng, list(AGG_NL))
    return {"agg": agg, "aggn": pick(rng, AGG_NL[agg]), "en": pick(rng, TABLE_NL["employees"]),
            "pay": pick(rng, COL_NL[("employees", "salary")])}, (agg,)


def s_dept_topn(rng, V):
    s, _ = s_dept(rng, V)
    n = pick(rng, [1, 3, 5, 10])
    s.update(n=n, nn=say_number(rng, n), pay=pick(rng, COL_NL[("employees", "salary")]))
    return s, ()


def s_dept_city(rng, V):
    c = pick(rng, V.cat[("departments", "city")])
    return {"city": c, "en": pick(rng, TABLE_NL["employees"]), "dn": pick(rng, TABLE_NL["departments"])}, ()


def s_customer(rng, V):
    return {"cust": pick(rng, V.names["customers"]), "cn": pick(rng, ["customer", "client"])}, ()


def s_status(rng, V):
    return {"s": pick(rng, V.cat[("orders", "status")]), "cn": pick(rng, TABLE_NL["customers"])}, ()


def s_category(rng, V):
    return {"cat": pick(rng, V.cat[("products", "category")]), "cn": pick(rng, TABLE_NL["customers"])}, ()


def s_plain(rng, V):
    return {"cn": pick(rng, TABLE_NL["customers"]), "pn": pick(rng, TABLE_NL["products"]),
            "en": pick(rng, TABLE_NL["employees"]), "dn": pick(rng, TABLE_NL["departments"])}, ()


def s_subq(rng, V):
    s, combo = s_col(rng, V, NUM_NAMED)
    op, word = pick(rng, [(">", pick(rng, ["more than", "above", "higher than"])),
                          ("<", pick(rng, ["less than", "below", "lower than"]))])
    s.update(op=op, cmp=word)
    return s, combo + (op,)


def s_topn_join(rng, V):
    n = pick(rng, [1, 3, 5, 10])
    return {"n": n, "nn": say_number(rng, n), "cn": pick(rng, TABLE_NL["customers"])}, ()


def s_dept_having(rng, V):
    x = V.threshold(rng, "employees", "salary")
    return {"x": x, "xn": say_number(rng, x), "dn": pick(rng, TABLE_NL["departments"]),
            "pay": pick(rng, COL_NL[("employees", "salary")])}, ()


# ---------------------------------------------------------------------------------------------- templates
@dataclass
class Template:
    id: str
    level: int
    sample: Callable
    sql: str
    q: list[str]  # the LAST phrasing is held out for test_phrasing


EJOIN = "employees e JOIN departments d ON e.department_id = d.id"
CJOIN = "customers c JOIN orders o ON o.customer_id = c.id"
FULL = CJOIN + " JOIN order_items oi ON oi.order_id = o.id JOIN products p ON p.id = oi.product_id"

TEMPLATES = [
    # ---------------------------------------------------------------- level 1: one table
    Template("topn_high", 1, s_topn, "SELECT * FROM {t} ORDER BY {col} DESC LIMIT {n}", [
        "give me top {nn} rows of {hi} {coln}", "show the {nn} {tn} with the {hi} {coln}",
        "which {nn} {tn} have the {hi} {coln}?", "top {nn} {tn} by {coln}",
        "list {tn} by {coln}, highest first, only {nn}"]),
    Template("topn_low", 1, s_topn, "SELECT * FROM {t} ORDER BY {col} ASC LIMIT {n}", [
        "give me the {nn} {tn} with the {lo} {coln}", "which {nn} {tn} have the {lo} {coln}?",
        "bottom {nn} {tn} by {coln}", "list {tn} by {coln}, lowest first, only {nn}"]),
    Template("recent", 1, lambda r, V: s_topn(r, V, DATE), "SELECT * FROM {t} ORDER BY {col} DESC LIMIT {n}", [
        "show the {nn} most recent {tn}", "latest {nn} {tn} by {coln}", "the newest {nn} {tn}?",
        "give me the last {nn} {tn} by {coln}"]),
    Template("filter_cat", 1, s_cat, "SELECT * FROM {t} WHERE {col} = '{v}'", [
        "show {np}", "list all {np}", "find {np}", "give me every row for {np}", "which rows are {np}?"]),
    Template("names_cat", 1, lambda r, V: _named(s_cat, r, V), "SELECT name FROM {t} WHERE {col} = '{v}'", [
        "names of {np}", "what are the names of {np}?", "just the names of {np}", "list the names: {np}"]),
    Template("num_gt", 1, s_numcmp, "SELECT name, {col} FROM {t} WHERE {col} > {x}", [
        "{tn} with {coln} above {xn}", "which {tn} have a {coln} greater than {xn}?",
        "show {tn} whose {coln} is more than {xn}", "{coln} over {xn}: which {tn}?"]),
    Template("num_lt", 1, s_numcmp, "SELECT name, {col} FROM {t} WHERE {col} < {x}", [
        "{tn} with {coln} below {xn}", "which {tn} have a {coln} less than {xn}?",
        "show {tn} whose {coln} is under {xn}", "{coln} lower than {xn}: which {tn}?"]),
    Template("num_between", 1, s_between, "SELECT name, {col} FROM {t} WHERE {col} BETWEEN {a} AND {b}", [
        "{tn} with {coln} between {an} and {bn}", "which {tn} have a {coln} from {an} to {bn}?",
        "show {tn} whose {coln} is in the range {an}-{bn}", "{coln} between {an} and {bn}, which {tn}?"]),
    Template("year", 1, s_year, "SELECT * FROM {t} WHERE strftime('%Y', {col}) = '{y}'", [
        "{tn} {verb} in {y}", "show all {tn} {verb} in {y}", "list {tn} {verb} during {y}",
        "which {tn} were {verb} in {y}?"]),
    Template("lookup", 1, s_name, "SELECT * FROM {t} WHERE name = '{name}'", [
        "show details of {name}", "what do we know about {name}?", "find the {one} called {name}",
        "info on {one} {name}"]),
    Template("first_name", 1, s_person_part, "SELECT name FROM {t} WHERE name LIKE '{first} %'", [
        "{tn} whose first name is {first}", "which {tn} are called {first}?", "find {tn} named {first}",
        "list the {first}s among the {tn}"]),
    Template("last_name", 1, s_person_part, "SELECT name FROM {t} WHERE name LIKE '% {last}'", [
        "{tn} with surname {last}", "which {tn} have the last name {last}?", "find the {last} family among {tn}",
        "{tn} whose family name is {last}"]),
    Template("distinct", 1, lambda r, V: s_group(r, V), "SELECT DISTINCT {cat} FROM {t}", [
        "list the different {catn} values of {tn}", "what {catn}s do the {tn} have?",
        "unique {catn}s of {tn}", "which distinct {catn}s appear in {tn}?"]),
    # ---------------------------------------------------------------- level 2: aggregates
    Template("count", 2, s_table, "SELECT COUNT(*) FROM {t}", [
        "how many {tn} are there?", "count the {tn}", "number of {tn}", "total number of {tn}?"]),
    Template("count_cat", 2, s_cat, "SELECT COUNT(*) FROM {t} WHERE {col} = '{v}'", [
        "how many {np}?", "count {np}", "number of {np}", "how many {np} are there"]),
    Template("agg", 2, s_agg, "SELECT {agg}({col}) FROM {t}", [
        "what is the {aggn} {coln} of {tn}?", "{aggn} {coln} across all {tn}", "give me the {aggn} {coln}",
        "{tn}: {aggn} {coln}?"]),
    Template("agg_where", 2, s_agg_where, "SELECT {agg}({col}) FROM {t} WHERE {cat} = '{v}'", [
        "{aggn} {coln} of {np}", "what is the {aggn} {coln} for {np}?", "{np}: {aggn} {coln}",
        "compute the {aggn} {coln} of {np}"]),
    Template("group_count", 2, s_group, "SELECT {cat}, COUNT(*) FROM {t} GROUP BY {cat}", [
        "how many {tn} per {catn}?", "count {tn} by {catn}", "number of {tn} in each {catn}",
        "{tn} per {catn}"]),
    Template("group_agg", 2, lambda r, V: s_group(r, V, with_agg=True),
             "SELECT {cat}, {agg}({col}) FROM {t} GROUP BY {cat}", [
        "{aggn} {coln} per {catn}", "{aggn} {coln} of {tn} by {catn}", "for each {catn}, the {aggn} {coln}",
        "what is the {aggn} {coln} in every {catn}?"]),
    Template("group_most", 2, s_group,
             "SELECT {cat}, COUNT(*) FROM {t} GROUP BY {cat} ORDER BY COUNT(*) DESC LIMIT 1", [
        "which {catn} has the most {tn}?", "{catn} with the most {tn}", "most common {catn} among {tn}",
        "what {catn} do most {tn} have?"]),
    Template("having", 2, s_having, "SELECT {cat} FROM {t} GROUP BY {cat} HAVING COUNT(*) > {k}", [
        "{catn}s with more than {kn} {tn}", "which {catn}s have over {kn} {tn}?",
        "list {catn}s that have more than {kn} {tn}", "{catn} values shared by more than {kn} {tn}"]),
    # ---------------------------------------------------------------- level 3: two tables
    Template("dept_staff", 3, s_dept, f"SELECT e.name FROM {EJOIN} WHERE d.name = '{{dept}}'", [
        "{en} in the {dept} department", "who works in {dept}?", "list the {dept} team",
        "names of {en} in {dept}", "show everyone working in {dept}"]),
    Template("dept_count", 3, s_plain, f"SELECT d.name, COUNT(*) FROM {EJOIN} GROUP BY d.name", [
        "how many {en} in each department?", "headcount per department", "number of {en} per {dn}",
        "department sizes"]),
    Template("dept_agg", 3, s_dept_agg, f"SELECT d.name, {{agg}}(e.salary) FROM {EJOIN} GROUP BY d.name", [
        "{aggn} {pay} per department", "{aggn} {pay} of {en} in each department",
        "for every department, the {aggn} {pay}", "department by {aggn} {pay}"]),
    Template("dept_top", 3, s_dept_topn,
             f"SELECT e.name, e.salary FROM {EJOIN} WHERE d.name = '{{dept}}' ORDER BY e.salary DESC LIMIT {{n}}", [
        "top {nn} earners in {dept}", "who are the {nn} best paid {en} in {dept}?",
        "highest {pay} in {dept}, top {nn}", "{dept}: top {nn} by {pay}"]),
    Template("emp_dept", 3, lambda r, V: s_name(r, V, ["employees"]),
             f"SELECT d.name FROM {EJOIN} WHERE e.name = '{{name}}'", [
        "which department is {name} in?", "what team does {name} work for?", "department of {name}",
        "where does {name} work?"]),
    Template("dept_city_staff", 3, s_dept_city, f"SELECT e.name FROM {EJOIN} WHERE d.city = '{{city}}'", [
        "{en} of {dn} based in {city}", "who works for a department located in {city}?",
        "{en} whose department is in {city}", "staff of the {city} {dn}"]),
    Template("cust_orders", 3, s_customer,
             f"SELECT o.id, o.order_date, o.status FROM {CJOIN} WHERE c.name = '{{cust}}'", [
        "orders placed by {cust}", "show {cust}'s orders", "list all orders of {cn} {cust}",
        "what orders did {cust} make?"]),
    Template("orders_per_city", 3, s_plain, f"SELECT c.city, COUNT(*) FROM {CJOIN} GROUP BY c.city", [
        "number of orders per city", "how many orders from each city?", "orders by {cn} city",
        "count orders per city of the {cn}"]),
    Template("no_orders", 3, s_plain,
             "SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.id WHERE o.id IS NULL", [
        "{cn} who never ordered", "which {cn} have no orders?", "{cn} without any order",
        "list {cn} that never placed an order"]),
    Template("never_sold", 3, s_plain,
             "SELECT p.name FROM products p LEFT JOIN order_items oi ON oi.product_id = p.id WHERE oi.order_id IS NULL", [
        "{pn} that were never ordered", "which {pn} have never been sold?", "{pn} with no orders",
        "unsold {pn}"]),
    Template("cust_status", 3, s_status, f"SELECT DISTINCT c.name FROM {CJOIN} WHERE o.status = '{{s}}'", [
        "{cn} with {s} orders", "which {cn} have an order that is {s}?", "names of {cn} with a {s} order",
        "{cn} who have orders in status {s}"]),
    # ---------------------------------------------------------------- level 4: 3+ tables, subqueries
    Template("above_avg", 4, s_subq, "SELECT name, {col} FROM {t} WHERE {col} {op} (SELECT AVG({col}) FROM {t})", [
        "{tn} with {coln} {cmp} the average", "which {tn} have a {coln} {cmp} average?",
        "{tn} whose {coln} is {cmp} the mean", "compared to the average {coln}, which {tn} are {cmp} it?"]),
    Template("max_row", 4, lambda r, V: s_col(r, V, NUM_NAMED),
             "SELECT name, {col} FROM {t} WHERE {col} = (SELECT MAX({col}) FROM {t})", [
        "which of the {tn} has the highest {coln}?", "the {tn} with the maximum {coln}",
        "who has the biggest {coln} among {tn}?", "single highest {coln}: which one of the {tn}?"]),
    Template("above_dept_avg", 4, s_plain,
             "SELECT e.name, e.salary FROM employees e WHERE e.salary > "
             "(SELECT AVG(salary) FROM employees WHERE department_id = e.department_id)", [
        "{en} who earn more than their department's average", "who is paid above the average of their own team?",
        "{en} with salary above their department average", "above-average earners within each department"]),
    Template("revenue_cat", 4, s_plain,
             "SELECT p.category, SUM(oi.quantity * p.price) FROM order_items oi JOIN products p ON p.id = oi.product_id "
             "GROUP BY p.category", [
        "total sales per category", "revenue by product category", "how much money did each category make?",
        "sum of sales for every category"]),
    Template("bought_cat", 4, s_category, f"SELECT DISTINCT c.name FROM {FULL} WHERE p.category = '{{cat}}'", [
        "{cn} who bought {cat}", "which {cn} ordered {cat} products?", "names of {cn} that purchased {cat}",
        "who has bought something in {cat}?"]),
    Template("cust_products", 4, s_customer, f"SELECT DISTINCT p.name FROM {FULL} WHERE c.name = '{{cust}}'", [
        "what did {cust} buy?", "products ordered by {cust}", "list items purchased by {cn} {cust}",
        "which products has {cust} ordered?"]),
    Template("top_spenders", 4, s_topn_join,
             f"SELECT c.name, SUM(oi.quantity * p.price) AS total FROM {FULL} GROUP BY c.name ORDER BY total DESC LIMIT {{n}}", [
        "top {nn} {cn} by spending", "who are the {nn} biggest spenders?", "{nn} {cn} who spent the most",
        "rank {cn} by total spend, top {nn}"]),
    Template("dept_avg_above", 4, s_dept_having,
             f"SELECT d.name FROM {EJOIN} GROUP BY d.name HAVING AVG(e.salary) > {{x}}", [
        "{dn} whose average {pay} is above {xn}", "which departments pay more than {xn} on average?",
        "{dn} with mean {pay} over {xn}", "departments averaging above {xn}"]),
    Template("dept_has_rich", 4, s_dept_having,
             "SELECT name FROM departments WHERE id IN (SELECT department_id FROM employees WHERE salary > {x})", [
        "{dn} that have someone earning more than {xn}", "which departments employ a person paid above {xn}?",
        "{dn} with at least one {pay} over {xn}", "departments where anyone makes more than {xn}"]),
]


def _named(sampler, rng, V):
    """Like sampler, but only tables with a `name` column (SELECT name FROM ...)."""
    while True:
        s, combo = sampler(rng, V)
        if s["t"] in NAMED:
            return s, combo


TEMPLATE_BY_ID = {t.id: t for t in TEMPLATES}


# ---------------------------------------------------------------------------------------------- noise
def add_noise(rng, q: str) -> str:
    """One kind of realistic mess: all lower case, all caps, missing '?', or one typo in a longer word."""
    kind = rng.choice(["lower", "upper", "noq", "typo", "typo"])
    if kind == "lower":
        return q.lower()
    if kind == "upper":
        return q.upper()
    if kind == "noq":
        return q.rstrip("?")
    words = q.split()
    idx = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 5]
    if not idx:
        return q.lower()
    i = rng.choice(idx)
    w = words[i]
    j = rng.randrange(1, len(w) - 1)
    swapped = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    dropped = w[:j] + w[j + 1:]
    words[i] = dropped if swapped == w or rng.random() < 0.5 else swapped  # swapping "ee" would change nothing
    return " ".join(words)


def capitalise(q: str) -> str:
    return q[0].upper() + q[1:]


# ---------------------------------------------------------------------------------------------- generation
def runs(con, sql: str) -> bool:
    try:
        con.execute(sql).fetchmany(1)
        return True
    except sqlite3.Error:
        return False


def generate_pairs(n: int, seed: int = 0, db_path: Path = DB_PATH, noise: float = 0.1,
                   per_template: int = 5000) -> list[dict]:
    """Up to n unique (question, SQL) pairs, at most `per_template` per template: templates with many slot values
    (names, thresholds) would otherwise drown the ones with few (e.g. 'revenue per category' has ~200 distinct
    questions). A question that comes out of two different SQL queries is ambiguous, so it is dropped entirely."""
    rng = random.Random(seed)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    V = Values(con)
    by_key: dict[str, dict] = {}  # key = the clean question in lower case
    ambiguous: set[str] = set()
    count = {t.id: 0 for t in TEMPLATES}
    attempts = 0
    while len(by_key) < n and attempts < n * 30:
        attempts += 1
        open_tpls = [t for t in TEMPLATES if count[t.id] < per_template]
        if not open_tpls:
            break
        tpl = rng.choice(open_tpls)
        slots, combo = tpl.sample(rng, V)
        p = rng.randrange(len(tpl.q))
        clean = tpl.q[p].format(**slots)
        sql = tpl.sql.format(**slots)
        # De-duplicate on the CLEAN question, before noise: otherwise templates with few distinct questions run out
        # of new clean ones and fill their quota with noisy variants (a typo makes a "new" question).
        key = clean.lower()
        if key in ambiguous:
            continue
        if key in by_key:
            if by_key[key]["sql"] != sql:
                ambiguous.add(key)
                count[by_key.pop(key)["template"]] -= 1
            continue
        if not runs(con, sql):
            continue
        q = capitalise(clean) if rng.random() < 0.5 else clean
        if rng.random() < noise:
            q = add_noise(rng, q)
        by_key[key] = {"question": q, "sql": sql, "level": tpl.level, "template": tpl.id, "phrasing": p,
                       "combo": "|".join((tpl.id,) + combo)}
        count[tpl.id] += 1
    con.close()
    return list(by_key.values())


def _hash01(s: str) -> float:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_pairs(pairs: list[dict], template_frac: float = 0.15, val_frac: float = 0.03, seed: int = 0) -> dict:
    """See the module docstring. Only templates with 3+ structural combos lose some to test_template, so every
    template keeps training data."""
    combos_per_tpl: dict[str, set] = {}
    for p in pairs:
        combos_per_tpl.setdefault(p["template"], set()).add(p["combo"])
    held_combo = {c for t, cs in combos_per_tpl.items() if len(cs) >= 3 for c in cs if _hash01(c) < template_frac}
    out = {"train": [], "val": [], "test_phrasing": [], "test_template": []}
    rng = random.Random(seed)
    for p in pairs:
        last = p["phrasing"] == len(TEMPLATE_BY_ID[p["template"]].q) - 1
        if p["combo"] in held_combo:
            if not last:  # new shape, familiar wording: isolates the shape effect
                out["test_template"].append(p)
        elif last:
            out["test_phrasing"].append(p)
        else:
            out["val" if rng.random() < val_frac else "train"].append(p)
    return out


def normalise_sql(sql: str) -> str:
    """For exact match: collapse whitespace, lower-case everything outside string literals."""
    parts = re.split(r"('(?:[^']|'')*')", sql.strip().rstrip(";"))
    return "".join(p if p.startswith("'") else re.sub(r"\s+", " ", p).lower() for p in parts).strip()
