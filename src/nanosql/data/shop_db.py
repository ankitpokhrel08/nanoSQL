"""Toy SQLite database: a shop (customers, products, orders, order_items) and its staff (departments, employees).

Used as the execution referee: generated SQL is valid iff it runs on this DB.
Deterministic: the same seed always produces the same database. Build with `scripts/build_data.py`.
The staff tables (M3) use their own random generator, so adding them left the four shop tables byte-identical:
the M1/M2 corpora and checkpoints still match this database (tests/test_data.py checks a fingerprint).
"""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from nanosql.paths import DB_PATH

SCHEMA = """
CREATE TABLE customers (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    city        TEXT NOT NULL,
    signup_date DATE NOT NULL
);
CREATE TABLE products (
    id       INTEGER PRIMARY KEY,
    name     TEXT NOT NULL,
    category TEXT NOT NULL,
    price    REAL NOT NULL
);
CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    order_date  DATE NOT NULL,
    status      TEXT NOT NULL
);
CREATE TABLE order_items (
    order_id   INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity   INTEGER NOT NULL,
    PRIMARY KEY (order_id, product_id)
);
CREATE TABLE departments (
    id     INTEGER PRIMARY KEY,
    name   TEXT NOT NULL,
    city   TEXT NOT NULL,
    budget REAL NOT NULL
);
CREATE TABLE employees (
    id            INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(id),
    city          TEXT NOT NULL,
    salary        REAL NOT NULL,
    hire_date     DATE NOT NULL
);
"""
TABLES = ["customers", "products", "orders", "order_items", "departments", "employees"]

CITIES = ["Kathmandu", "Lalitpur", "Bhaktapur", "Pokhara", "Biratnagar", "Chitwan", "Dharan", "Butwal"]
# Kathmandu valley is bigger, so weight it more: gives GROUP BY city non-uniform answers
CITY_WEIGHTS = [30, 15, 10, 15, 10, 8, 6, 6]
STATUSES = ["pending", "shipped", "delivered", "cancelled"]

FIRST_NAMES = [
    "Aarav", "Aashish", "Anil", "Anjali", "Asmita", "Bibek", "Bikash", "Binita", "Deepak", "Dipesh",
    "Gita", "Hari", "Ishan", "Kabita", "Kiran", "Krishna", "Laxmi", "Manish", "Maya", "Nabin",
    "Nisha", "Pooja", "Prakash", "Pratima", "Rabin", "Rajesh", "Ramesh", "Rita", "Roshan", "Sabina",
    "Sagar", "Samir", "Sandeep", "Sarita", "Shreya", "Sita", "Sujan", "Sunita", "Suraj", "Usha",
]
LAST_NAMES = [
    "Adhikari", "Bhandari", "Bhattarai", "Chaudhary", "Gurung", "Karki", "Khadka", "Koirala",
    "Lama", "Magar", "Maharjan", "Pandey", "Pokhrel", "Rai", "Sharma", "Shrestha", "Tamang",
    "Thapa", "Upreti", "Yadav",
]

# category -> (product nouns, brands/adjectives, price range in NPR)
PRODUCTS = {
    "electronics": (["Phone", "Laptop", "Headphones", "Charger", "Speaker", "Smartwatch", "Tablet", "Keyboard"],
                    ["Pro", "Lite", "Max", "Mini", "Plus"], (500, 150000)),
    "books": (["Novel", "Cookbook", "Atlas", "Poetry Book", "Textbook", "Comic", "Biography"],
              ["Classic", "Illustrated", "Pocket", "Deluxe", "Student"], (200, 3000)),
    "clothing": (["Jacket", "T-Shirt", "Kurta", "Jeans", "Sweater", "Shawl", "Cap"],
                 ["Cotton", "Wool", "Pashmina", "Denim", "Hemp"], (300, 12000)),
    "grocery": (["Rice", "Tea", "Lentils", "Honey", "Spice Mix", "Coffee", "Ghee"],
                ["Organic", "Premium", "Himalayan", "Local", "Family"], (80, 2500)),
    "sports": (["Football", "Cricket Bat", "Yoga Mat", "Racket", "Trekking Pole", "Helmet", "Gloves"],
               ["Pro", "Junior", "Trail", "Club", "Elite"], (400, 20000)),
}

# department -> (share of employees, monthly salary range in NPR): IT and finance pay more, warehouse less
DEPARTMENTS = {
    "sales": (0.25, (35_000, 120_000)),
    "warehouse": (0.20, (25_000, 60_000)),
    "support": (0.18, (30_000, 80_000)),
    "marketing": (0.12, (45_000, 150_000)),
    "finance": (0.10, (60_000, 220_000)),
    "IT": (0.15, (70_000, 300_000)),
}
N_EMPLOYEES = 300
HIRE_START = date(2015, 1, 1)

N_CUSTOMERS = 200
N_PRODUCTS = 100
N_ORDERS = 1000
N_ORDER_ITEMS = 3000

START = date(2022, 1, 1)
END = date(2025, 12, 31)


def rand_date(rng: random.Random, lo: date, hi: date) -> date:
    return lo + timedelta(days=rng.randint(0, (hi - lo).days))


def build(path: Path = DB_PATH, seed: int = 42) -> Path:
    rng = random.Random(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)

    # customers: unique full names
    names = rng.sample([f"{f} {l}" for f in FIRST_NAMES for l in LAST_NAMES], N_CUSTOMERS)
    customers = []
    for i, name in enumerate(names, start=1):
        city = rng.choices(CITIES, weights=CITY_WEIGHTS)[0]
        signup = rand_date(rng, START, END - timedelta(days=60))
        customers.append((i, name, city, signup.isoformat()))
    con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)

    # products: 20 per category, unique names
    products, pid = [], 1
    per_cat = N_PRODUCTS // len(PRODUCTS)
    for category, (nouns, adjs, (lo, hi)) in PRODUCTS.items():
        for name in rng.sample([f"{a} {n}" for a in adjs for n in nouns], per_cat):
            price = round(rng.uniform(lo, hi) / 10) * 10 - 1  # 1299-style prices
            products.append((pid, name, category, float(max(price, 49))))
            pid += 1
    con.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)

    # orders: after the customer's signup; recent orders are more likely to be pending/shipped
    # some customers order a lot, some never (so LEFT JOIN ... IS NULL has answers)
    active = rng.sample(customers, int(N_CUSTOMERS * 0.85))
    activity = [rng.paretovariate(1.5) for _ in active]
    orders = []
    for oid in range(1, N_ORDERS + 1):
        cid, _, _, signup = rng.choices(active, weights=activity)[0]
        odate = rand_date(rng, date.fromisoformat(signup), END)
        if (END - odate).days < 30:
            status = rng.choices(STATUSES, weights=[45, 40, 10, 5])[0]
        else:
            status = rng.choices(STATUSES, weights=[2, 3, 85, 10])[0]
        orders.append((oid, cid, odate.isoformat(), status))
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)

    # order_items: every order gets >= 1 item, the rest spread randomly; (order, product) unique
    pairs = set()
    for oid in range(1, N_ORDERS + 1):
        pairs.add((oid, rng.randint(1, N_PRODUCTS)))
    while len(pairs) < N_ORDER_ITEMS:
        pairs.add((rng.randint(1, N_ORDERS), rng.randint(1, N_PRODUCTS)))
    items = [(o, p, rng.choices([1, 2, 3, 4, 5], weights=[50, 25, 12, 8, 5])[0]) for o, p in sorted(pairs)]
    con.executemany("INSERT INTO order_items VALUES (?, ?, ?)", items)

    build_staff(con, random.Random(seed + 1))  # separate generator: the shop tables above stay unchanged
    con.commit()
    con.close()
    return path



def build_staff(con: sqlite3.Connection, rng: random.Random) -> None:
    """departments (6) and employees (300). Salaries: log-uniform inside each department's range, so most people
    earn near the bottom and a few much more (a realistic long tail); rounded to the nearest 500 NPR."""
    depts = []
    for i, name in enumerate(DEPARTMENTS, start=1):
        city = rng.choices(CITIES, weights=CITY_WEIGHTS)[0]
        budget = float(rng.randrange(2_000_000, 20_000_000, 100_000))
        depts.append((i, name, city, budget))
    con.executemany("INSERT INTO departments VALUES (?, ?, ?, ?)", depts)

    names = rng.sample([f"{f} {l}" for f in FIRST_NAMES for l in LAST_NAMES], N_EMPLOYEES)
    shares = [share for share, _ in DEPARTMENTS.values()]
    employees = []
    for eid, name in enumerate(names, start=1):
        d = rng.choices(range(len(depts)), weights=shares)[0]
        lo, hi = list(DEPARTMENTS.values())[d][1]
        salary = round(lo * (hi / lo) ** rng.random() / 500) * 500
        # most staff work in their department's city, some elsewhere (remote / branch offices)
        city = depts[d][2] if rng.random() < 0.7 else rng.choices(CITIES, weights=CITY_WEIGHTS)[0]
        hired = rand_date(rng, HIRE_START, END)
        employees.append((eid, name, d + 1, city, float(salary), hired.isoformat()))
    con.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?)", employees)


def table_counts(path: Path = DB_PATH) -> dict[str, int]:
    con = sqlite3.connect(path)
    return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}
