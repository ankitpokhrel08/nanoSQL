"""Template-based synthetic SQL generator for shop.db (difficulty levels 1-4).

Pipeline: sample a template + values -> execute on shop.db -> keep only queries that run
-> de-duplicate -> split train/val by *skeleton* (query with literals replaced) so val
contains query shapes the model never saw in train.

Output (via scripts/build_data.py): artifacts/data/sql_corpus/{train,val}.txt, one query per line.
"""

import hashlib
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from nanosql.paths import DB_PATH

# ---------------------------------------------------------------------------
# schema metadata
# ---------------------------------------------------------------------------
# column kinds: id (PK), fk, text (free text), cat (few distinct values), num, int, date
SCHEMA = {
    "customers": {"alias": "c", "cols": {"id": "id", "name": "text", "city": "cat", "signup_date": "date"}},
    "products": {"alias": "p", "cols": {"id": "id", "name": "text", "category": "cat", "price": "num"}},
    "orders": {"alias": "o", "cols": {"id": "id", "customer_id": "fk", "order_date": "date", "status": "cat"}},
    "order_items": {"alias": "oi", "cols": {"order_id": "fk", "product_id": "fk", "quantity": "int"}},
}

# foreign-key edges: (table_a, col_a, table_b, col_b)
EDGES = [
    ("customers", "id", "orders", "customer_id"),
    ("orders", "id", "order_items", "order_id"),
    ("products", "id", "order_items", "product_id"),
]

AGGS = ["COUNT", "SUM", "AVG", "MIN", "MAX"]
LEVEL_WEIGHTS = {1: 0.33, 2: 0.30, 3: 0.22, 4: 0.15}
LIMITS = [1, 3, 5, 10, 20]


def cols_of(table, *kinds):
    return [c for c, k in SCHEMA[table]["cols"].items() if not kinds or k in kinds]


class Values:
    """Real values pulled from the database so WHERE clauses usually match something."""

    def __init__(self, con: sqlite3.Connection):
        self.distinct = {}
        for t, meta in SCHEMA.items():
            for c, kind in meta["cols"].items():
                if kind in ("cat", "text", "date", "int", "num"):
                    rows = con.execute(f"SELECT DISTINCT {c} FROM {t} ORDER BY {c}").fetchall()
                    self.distinct[(t, c)] = [r[0] for r in rows]
        self.max_id = {t: con.execute(f"SELECT MAX(rowid) FROM {t}").fetchone()[0] for t in SCHEMA}

    def literal(self, rng, table, col):
        kind = SCHEMA[table]["cols"][col]
        if kind in ("id", "fk"):
            target = {"customer_id": "customers", "order_id": "orders", "product_id": "products"}.get(col, table)
            return str(rng.randint(1, self.max_id[target]))
        v = rng.choice(self.distinct[(table, col)])
        if kind == "num":
            # round to a "human" threshold: 1500, 20000 ...
            mag = 10 ** max(len(str(int(v))) - 2, 0)
            return str(int(round(v / mag) * mag))
        if kind == "int":
            return str(v)
        return quote(v)


def quote(v: str) -> str:
    return "'" + str(v).replace("'", "''") + "'"


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------
def pick_col(rng, table, exclude=()):
    """Pick a column to filter on; ids/fks are rarer than meaningful columns."""
    cols = [c for c in cols_of(table) if c not in exclude] or cols_of(table)
    weights = [0.25 if SCHEMA[table]["cols"][c] in ("id", "fk") else 1.0 for c in cols]
    return rng.choices(cols, weights=weights)[0]


def condition(rng, V, table, prefix="", col=None):
    """One WHERE predicate on `table`. `prefix` is the alias + '.' for joins."""
    col = col or pick_col(rng, table)
    kind = SCHEMA[table]["cols"][col]
    ref = prefix + col
    if kind == "cat":
        r = rng.random()
        if r < 0.6:
            return f"{ref} = {V.literal(rng, table, col)}"
        if r < 0.75:
            return f"{ref} != {V.literal(rng, table, col)}"
        vals = sorted({V.literal(rng, table, col) for _ in range(rng.randint(2, 3))})
        return f"{ref} {'NOT IN' if rng.random() < 0.2 else 'IN'} ({', '.join(vals)})"
    if kind == "text":
        if rng.random() < 0.5:
            return f"{ref} = {V.literal(rng, table, col)}"
        word = rng.choice(V.distinct[(table, col)]).split()[rng.randint(0, 1)]
        pattern = rng.choice([f"{word}%", f"%{word}%", f"%{word}"])
        return f"{ref} LIKE {quote(pattern)}"
    if kind == "date":
        a, b = sorted([V.literal(rng, table, col), V.literal(rng, table, col)])
        r = rng.random()
        if r < 0.35:
            return f"{ref} BETWEEN {a} AND {b}"
        if r < 0.75:
            return f"{ref} {rng.choice(['>', '>=', '<', '<='])} {a}"
        year = rng.choice(["2022", "2023", "2024", "2025"])
        return f"strftime('%Y', {ref}) = '{year}'"
    # numeric: num, int, id, fk
    if rng.random() < 0.2 and kind in ("num", "int"):
        a, b = sorted([V.literal(rng, table, col), V.literal(rng, table, col)], key=float)
        return f"{ref} BETWEEN {a} AND {b}"
    op = rng.choice(["=", ">", "<", ">=", "<="]) if kind != "fk" else rng.choice(["=", "=", "<", ">"])
    return f"{ref} {op} {V.literal(rng, table, col)}"


def where(rng, V, table, prefix="", p=0.75, max_conds=3):
    if rng.random() > p:
        return ""
    n = rng.choices([1, 2, 3], weights=[60, 30, 10])[0]
    n = min(n, max_conds)
    cols = []
    for _ in range(n):  # never filter the same column twice (avoids `x > 5 AND x = 3`)
        cols.append(pick_col(rng, table, exclude=cols))
    conds = [condition(rng, V, table, prefix, col=c) for c in dict.fromkeys(cols)]
    out = conds[0]
    for c in conds[1:]:
        out += f" {rng.choice(['AND', 'AND', 'OR'])} {c}"
    return " WHERE " + out


def limit(rng, p=0.35):
    return f" LIMIT {rng.choice(LIMITS)}" if rng.random() < p else ""


def direction(rng):
    return rng.choice(["", " ASC", " DESC", " DESC"])


def agg_expr(rng, table, prefix=""):
    """An aggregate over a sensible column of `table`."""
    f = rng.choice(AGGS)
    if f == "COUNT":
        if rng.random() < 0.7:
            return "COUNT(*)"
        c = rng.choice(cols_of(table, "id", "cat", "fk", "text"))
        return f"COUNT(DISTINCT {prefix}{c})" if rng.random() < 0.5 else f"COUNT({prefix}{c})"
    num = cols_of(table, "num", "int")
    if not num:
        if f in ("MIN", "MAX"):
            return f"{f}({prefix}{rng.choice(cols_of(table, 'date', 'text'))})"
        return "COUNT(*)"
    c = prefix + rng.choice(num)
    if f == "AVG" and rng.random() < 0.5:
        return f"ROUND(AVG({c}), 2)"
    return f"{f}({c})"


def alias_for(rng, agg: str) -> str:
    """A column alias that matches what the aggregate computes."""
    if "price" in agg and "quantity" in agg:
        return rng.choice(["revenue", "total"])
    f = agg.split("(")[0]
    if f == "ROUND":
        f = agg.split("(")[1]
    return {
        "COUNT": rng.choice(["n", "cnt", "num"]),
        "SUM": "total",
        "AVG": rng.choice(["avg_value", "average"]),
        "MIN": "min_value",
        "MAX": "max_value",
    }[f]


def edge_between(a, b):
    for t1, c1, t2, c2 in EDGES:
        if (t1, t2) == (a, b) or (t1, t2) == (b, a):
            return t1, c1, t2, c2
    return None


def on_clause(t1, c1, t2, c2):
    a1, a2 = SCHEMA[t1]["alias"], SCHEMA[t2]["alias"]
    return f"{a1}.{c1} = {a2}.{c2}"


# ---------------------------------------------------------------------------
# level 1: single table, SELECT + WHERE
# ---------------------------------------------------------------------------
def level1(rng, V):
    t = rng.choice(list(SCHEMA))
    cols = list(SCHEMA[t]["cols"])
    r = rng.random()
    if r < 0.12:
        sel = "*"
    elif r < 0.25:
        sel = "DISTINCT " + rng.choice(cols_of(t, "cat", "date", "text", "int", "fk") or cols)
    else:
        k = rng.choices([1, 2, 3], weights=[45, 40, 15])[0]
        sel = ", ".join(rng.sample(cols, min(k, len(cols))))
    q = f"SELECT {sel} FROM {t}" + where(rng, V, t, p=0.85)
    if rng.random() < 0.4:
        q += f" ORDER BY {rng.choice(cols)}{direction(rng)}"
    return q + limit(rng)


# ---------------------------------------------------------------------------
# level 2: aggregation, GROUP BY / HAVING / ORDER BY / LIMIT
# ---------------------------------------------------------------------------
def level2(rng, V):
    t = rng.choice(list(SCHEMA))
    if rng.random() < 0.35:
        # plain aggregate, no GROUP BY
        aggs = [agg_expr(rng, t) for _ in range(rng.choices([1, 2], weights=[75, 25])[0])]
        return f"SELECT {', '.join(dict.fromkeys(aggs))} FROM {t}" + where(rng, V, t, p=0.6)
    group_cols = cols_of(t, "cat", "fk")
    if t == "orders":
        group_cols.append("strftime('%Y', order_date)")
    g = rng.choice(group_cols)
    a = agg_expr(rng, t)
    alias = rng.random() < 0.3
    a_ref = a
    sel = f"{g}, {a}"
    if alias:
        name = alias_for(rng, a)
        sel = f"{g}, {a} AS {name}"
        a_ref = name
    q = f"SELECT {sel} FROM {t}" + where(rng, V, t, p=0.4, max_conds=2) + f" GROUP BY {g}"
    if rng.random() < 0.3:
        threshold = rng.choice([1, 2, 3, 5, 10, 20]) if a.startswith("COUNT") else V.literal(rng, t, cols_of(t, "num", "int")[0]) if cols_of(t, "num", "int") else rng.choice([1, 2, 5])
        q += f" HAVING {a} {rng.choice(['>', '>=', '<'])} {threshold}"
    if rng.random() < 0.6:
        q += f" ORDER BY {rng.choice([a_ref, a_ref, g])}{direction(rng)}"
    return q + limit(rng, p=0.4)


# ---------------------------------------------------------------------------
# level 3: two-table JOIN
# ---------------------------------------------------------------------------
def level3(rng, V):
    t1, c1, t2, c2 = rng.choice(EDGES)
    if rng.random() < 0.5:  # vary which table comes first
        t1, c1, t2, c2 = t2, c2, t1, c1
    a1, a2 = SCHEMA[t1]["alias"], SCHEMA[t2]["alias"]
    on = on_clause(t1, c1, t2, c2)

    r = rng.random()
    if r < 0.1 and "customers" in (t1, t2) and "orders" in (t1, t2):
        # anti-join: customers with no orders
        sel = rng.choice(["c.name", "c.name, c.city", "COUNT(*)", "c.city"])
        return f"SELECT {sel} FROM customers c LEFT JOIN orders o ON c.id = o.customer_id WHERE o.id IS NULL"
    if r < 0.1 and "products" in (t1, t2):
        sel = rng.choice(["p.name", "p.name, p.category", "COUNT(*)", "p.category"])
        return f"SELECT {sel} FROM products p LEFT JOIN order_items oi ON p.id = oi.product_id WHERE oi.order_id IS NULL"

    if r < 0.55:
        # row-level join
        picks = [f"{a1}.{c}" for c in cols_of(t1, "text", "cat", "date", "num", "int")]
        picks += [f"{a2}.{c}" for c in cols_of(t2, "text", "cat", "date", "num", "int")]
        sel = ", ".join(rng.sample(picks, min(rng.randint(1, 3), len(picks))))
        q = f"SELECT {sel} FROM {t1} {a1} JOIN {t2} {a2} ON {on}"
        wt, wa = rng.choice([(t1, a1), (t2, a2)])
        q += where(rng, V, wt, prefix=wa + ".", p=0.8, max_conds=2)
        if rng.random() < 0.35:
            q += f" ORDER BY {rng.choice(sel.split(', '))}{direction(rng)}"
        return q + limit(rng, p=0.45)

    # join + aggregate
    gt, ga = rng.choice([(t1, a1), (t2, a2)])
    g = f"{ga}.{rng.choice(cols_of(gt, 'cat', 'text'))}" if cols_of(gt, "cat", "text") else f"{ga}.{cols_of(gt, 'fk')[0]}"
    ot, oa = (t2, a2) if gt == t1 else (t1, a1)
    a = agg_expr(rng, ot, prefix=oa + ".")
    if "order_items" in (t1, t2) and "products" in (t1, t2) and rng.random() < 0.4:
        a = rng.choice(["SUM(oi.quantity * p.price)", "SUM(oi.quantity)", "ROUND(SUM(oi.quantity * p.price), 2)"])
    name = f" AS {alias_for(rng, a)}" if rng.random() < 0.4 else ""
    q = f"SELECT {g}, {a}{name} FROM {t1} {a1} JOIN {t2} {a2} ON {on}"
    wt, wa = rng.choice([(t1, a1), (t2, a2)])
    q += where(rng, V, wt, prefix=wa + ".", p=0.4, max_conds=1)
    q += f" GROUP BY {g}"
    if rng.random() < 0.2:
        q += f" HAVING {a} > {rng.choice([1, 2, 3, 5, 10])}"
    if rng.random() < 0.6:
        q += f" ORDER BY {name.replace(' AS ', '') or a}{direction(rng)}"
    return q + limit(rng, p=0.5)


# ---------------------------------------------------------------------------
# level 4: multi-join / subquery
# ---------------------------------------------------------------------------
CHAINS = [
    ["customers", "orders", "order_items"],
    ["orders", "order_items", "products"],
    ["customers", "orders", "order_items", "products"],
]


def join_chain(tables):
    t0 = tables[0]
    q = f"{t0} {SCHEMA[t0]['alias']}"
    for prev, cur in zip(tables, tables[1:]):
        e = edge_between(prev, cur)
        q += f" JOIN {cur} {SCHEMA[cur]['alias']} ON {on_clause(*e)}"
    return q


def level4(rng, V):
    r = rng.random()
    if r < 0.4:
        # multi-join
        chain = rng.choice(CHAINS)
        fr = join_chain(chain)
        has_p = "products" in chain
        if rng.random() < 0.6:
            gt = rng.choice([t for t in chain if cols_of(t, "cat", "text")])
            g = f"{SCHEMA[gt]['alias']}.{rng.choice(cols_of(gt, 'cat', 'text'))}"
            a = rng.choice(
                (["SUM(oi.quantity * p.price)", "ROUND(SUM(oi.quantity * p.price), 2)"] if has_p else [])
                + ["SUM(oi.quantity)", "COUNT(*)", "COUNT(DISTINCT o.id)"]
            )
            name = f" AS {alias_for(rng, a)}" if rng.random() < 0.5 else ""
            q = f"SELECT {g}, {a}{name} FROM {fr}"
            wt = rng.choice(chain)
            q += where(rng, V, wt, prefix=SCHEMA[wt]["alias"] + ".", p=0.4, max_conds=1)
            q += f" GROUP BY {g}"
            if rng.random() < 0.7:
                q += f" ORDER BY {name.replace(' AS ', '') or a}{direction(rng)}"
            return q + limit(rng, p=0.5)
        picks = [f"{SCHEMA[t]['alias']}.{c}" for t in chain for c in cols_of(t, "text", "cat", "date", "num", "int")]
        sel = ", ".join(rng.sample(picks, rng.randint(1, 3)))
        wt = rng.choice(chain)
        q = f"SELECT {sel} FROM {fr}" + where(rng, V, wt, prefix=SCHEMA[wt]["alias"] + ".", p=0.9, max_conds=2)
        return q + limit(rng, p=0.5)

    if r < 0.6:
        # scalar subquery comparison: WHERE price > (SELECT AVG(price) FROM products [WHERE ...])
        t, col = rng.choice([("products", "price"), ("order_items", "quantity")])
        sel = rng.choice(cols_of(t, "text", "cat", "num", "int", "fk"))
        sel = ", ".join(dict.fromkeys([sel, col])) if rng.random() < 0.5 else sel
        f = rng.choice(["AVG", "AVG", "MAX", "MIN"])
        inner = f"SELECT {f}({col}) FROM {t}" + where(rng, V, t, p=0.4, max_conds=1)
        op = rng.choice([">", "<", ">=", "<="]) if f == "AVG" else ("=" if rng.random() < 0.7 else rng.choice(["<", ">"]))
        q = f"SELECT {sel} FROM {t} WHERE {col} {op} ({inner})"
        if rng.random() < 0.4:
            q += f" ORDER BY {col}{direction(rng)}"
        return q + limit(rng, p=0.3)

    if r < 0.85:
        # IN / NOT IN subquery
        options = [
            ("customers", "id", "customer_id", "orders"),
            ("orders", "id", "order_id", "order_items"),
            ("products", "id", "product_id", "order_items"),
        ]
        outer, ocol, icol, inner_t = rng.choice(options)
        sel = ", ".join(rng.sample(cols_of(outer, "text", "cat", "date", "num"), rng.randint(1, 2)))
        neg = "NOT IN" if rng.random() < 0.3 else "IN"
        inner = f"SELECT {icol} FROM {inner_t}" + where(rng, V, inner_t, p=0.95, max_conds=2)
        if inner_t == "order_items" and rng.random() < 0.3:
            inner = f"SELECT oi.{icol} FROM order_items oi JOIN products p ON p.id = oi.product_id" + where(
                rng, V, "products", prefix="p.", p=1.0, max_conds=1
            )
        q = f"SELECT {sel} FROM {outer} WHERE {ocol} {neg} ({inner})"
        q += where(rng, V, outer, p=0.25, max_conds=1).replace(" WHERE ", " AND ")
        return q + limit(rng, p=0.3)

    # EXISTS (correlated)
    outer, inner_t, link = rng.choice([
        ("customers", "orders", "o.customer_id = c.id"),
        ("products", "order_items", "oi.product_id = p.id"),
        ("orders", "order_items", "oi.order_id = o.id"),
    ])
    oa, ia = SCHEMA[outer]["alias"], SCHEMA[inner_t]["alias"]
    sel = ", ".join(f"{oa}.{c}" for c in rng.sample(cols_of(outer, "text", "cat", "date", "num"), rng.randint(1, 2)))
    neg = "NOT EXISTS" if rng.random() < 0.3 else "EXISTS"
    cond = where(rng, V, inner_t, prefix=ia + ".", p=0.8, max_conds=1).replace(" WHERE ", " AND ")
    q = f"SELECT {sel} FROM {outer} {oa} WHERE {neg} (SELECT 1 FROM {inner_t} {ia} WHERE {link}{cond})"
    return q + limit(rng, p=0.3)


GENERATORS = {1: level1, 2: level2, 3: level3, 4: level4}

# ---------------------------------------------------------------------------
# skeleton + split
# ---------------------------------------------------------------------------
_STR = re.compile(r"'(?:[^']|'')*'")
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")


def skeleton(sql: str) -> str:
    """Replace literals with placeholders: the 'shape' of a query."""
    return _NUM.sub("<n>", _STR.sub("<s>", sql))


def is_val(sql: str, val_frac: float) -> bool:
    h = int(hashlib.md5(skeleton(sql).encode()).hexdigest()[:8], 16)
    return (h % 10_000) < val_frac * 10_000


def runs(con: sqlite3.Connection, sql: str) -> bool:
    try:
        con.execute(sql).fetchall()
        return True
    except sqlite3.Error:
        return False


def generate(n: int, seed: int = 0, db_path: Path = DB_PATH, val_frac: float = 0.1, show_progress=True):
    """Return (train, val, stats). n = target number of unique valid queries."""
    rng = random.Random(seed)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    V = Values(con)
    seen: dict[str, int] = {}
    attempts, failed = 0, 0
    levels, weights = list(LEVEL_WEIGHTS), list(LEVEL_WEIGHTS.values())
    max_attempts = n * 20
    bar = tqdm(total=n, disable=not show_progress, desc="generating")
    while len(seen) < n and attempts < max_attempts:
        attempts += 1
        lvl = rng.choices(levels, weights=weights)[0]
        sql = GENERATORS[lvl](rng, V)
        if sql in seen:
            continue
        if not runs(con, sql):
            failed += 1
            continue
        seen[sql] = lvl
        bar.update(1)
    bar.close()
    con.close()

    train, val = [], []
    for sql, lvl in seen.items():
        (val if is_val(sql, val_frac) else train).append(sql)
    stats = {
        "attempts": attempts,
        "failed_execution": failed,
        "unique_valid": len(seen),
        "pct_unique": 100 * len(seen) / attempts,
        "per_level": Counter(seen.values()),
        "avg_chars": sum(map(len, seen)) / max(len(seen), 1),
        "avg_words": sum(len(s.split()) for s in seen) / max(len(seen), 1),
        "train": len(train),
        "val": len(val),
        "train_skeletons": len({skeleton(s) for s in train}),
        "val_skeletons": len({skeleton(s) for s in val}),
    }
    return train, val, stats



def write_corpus(train: list[str], val: list[str], out_dir: Path, seed: int = 0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(val)
    (out_dir / "train.txt").write_text("\n".join(train) + "\n")
    (out_dir / "val.txt").write_text("\n".join(val) + "\n")


def format_stats(s: dict) -> str:
    lines = [
        f"attempts           {s['attempts']:,}",
        f"failed execution   {s['failed_execution']:,} ({100 * s['failed_execution'] / s['attempts']:.2f}%)",
        f"unique valid       {s['unique_valid']:,} ({s['pct_unique']:.1f}% of attempts)",
    ]
    for lvl in sorted(s["per_level"]):
        c = s["per_level"][lvl]
        lines.append(f"  level {lvl}          {c:,} ({100 * c / s['unique_valid']:.1f}%)")
    lines += [
        f"avg length         {s['avg_chars']:.0f} chars, {s['avg_words']:.1f} words",
        f"train / val        {s['train']:,} / {s['val']:,}",
        f"skeletons          {s['train_skeletons']:,} train / {s['val_skeletons']:,} val (disjoint)",
    ]
    return "\n".join(lines)
