"""Demo databases for the app and the Hugging Face Space (artifacts/demo/). Deterministic, made-up data.

    python scripts/build_demos.py      # -> artifacts/demo/library.sqlite, artifacts/demo/online_shop.sqlite

library      a small public library: authors, books, members, loans (some still out)
online_shop  a copy of the M3 shop database (scripts/build_data.py builds it first)
coffee_chain is built by hand and already lives in artifacts/demo/.
"""

import random
import shutil
import sqlite3
from datetime import date, timedelta

from nanosql.paths import ARTIFACTS, DB_PATH

OUT = ARTIFACTS / "demo"

AUTHORS = [("Toni Morrison", "USA"), ("Chinua Achebe", "Nigeria"), ("Haruki Murakami", "Japan"),
           ("Gabriel García Márquez", "Colombia"), ("Jane Austen", "UK"), ("Leo Tolstoy", "Russia"),
           ("Jhumpa Lahiri", "USA"), ("Parijat", "Nepal"), ("Arundhati Roy", "India"), ("Kazuo Ishiguro", "UK"),
           ("Chimamanda Ngozi Adichie", "Nigeria"), ("Isabel Allende", "Chile"), ("Orhan Pamuk", "Turkey"),
           ("Yuval Noah Harari", "Israel"), ("Mary Shelley", "UK")]
GENRES = ["novel", "short stories", "history", "science fiction", "classic", "memoir"]
TITLE_A = ["The Silent", "A House of", "Letters from", "The Last", "Rivers of", "The Glass", "Songs for",
           "Under the", "The Hidden", "Night in"]
TITLE_B = ["Garden", "Mountains", "Harbour", "Winter", "Lanterns", "Kingdom", "Archive", "Monsoon", "Orchard",
           "Station"]
FIRST = ["Aarav", "Sita", "Maya", "Liam", "Emma", "Noah", "Priya", "Bikash", "Sofia", "Yuki", "Omar", "Anita",
         "Lucas", "Mina", "Ravi", "Grace", "Hari", "Zara", "Ken", "Asha"]
LAST = ["Sharma", "Thapa", "Gurung", "Smith", "Rai", "Khan", "Tanaka", "Garcia", "Shrestha", "Brown"]


def library(path):
    rng = random.Random(7)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE author (author_id INTEGER PRIMARY KEY, full_name TEXT NOT NULL, country TEXT);
        CREATE TABLE book (book_id INTEGER PRIMARY KEY, title TEXT NOT NULL,
                           author_id INTEGER REFERENCES author(author_id), published_year INTEGER, genre TEXT,
                           pages INTEGER);
        CREATE TABLE member (member_id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT, joined DATE);
        CREATE TABLE loan (loan_id INTEGER PRIMARY KEY, book_id INTEGER REFERENCES book(book_id),
                           member_id INTEGER REFERENCES member(member_id), loan_date DATE, due_date DATE,
                           returned_date DATE);
    """)
    con.executemany("INSERT INTO author VALUES (?, ?, ?)", [(i + 1, n, c) for i, (n, c) in enumerate(AUTHORS)])
    titles = rng.sample([f"{a} {b}" for a in TITLE_A for b in TITLE_B], 60)
    con.executemany("INSERT INTO book VALUES (?, ?, ?, ?, ?, ?)",
                    [(i + 1, t, rng.randint(1, len(AUTHORS)), rng.randint(1818, 2024), rng.choice(GENRES),
                      rng.randint(120, 900)) for i, t in enumerate(titles)])
    cities = ["Kathmandu", "Pokhara", "Lalitpur", "Bhaktapur", "Biratnagar"]
    con.executemany("INSERT INTO member VALUES (?, ?, ?, ?)",
                    [(i + 1, f"{rng.choice(FIRST)} {rng.choice(LAST)}", rng.choice(cities),
                      (date(2019, 1, 1) + timedelta(days=rng.randint(0, 2000))).isoformat()) for i in range(40)])
    loans = []
    for i in range(300):
        start = date(2024, 1, 1) + timedelta(days=rng.randint(0, 700))
        back = start + timedelta(days=rng.randint(3, 40))
        loans.append((i + 1, rng.randint(1, 60), rng.randint(1, 40), start.isoformat(),
                      (start + timedelta(days=21)).isoformat(),
                      None if back > date(2025, 12, 1) else back.isoformat()))
    con.executemany("INSERT INTO loan VALUES (?, ?, ?, ?, ?, ?)", loans)
    con.commit()
    con.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    library(OUT / "library.sqlite")
    if DB_PATH.exists():
        shutil.copy(DB_PATH, OUT / "online_shop.sqlite")
    for p in sorted(OUT.glob("*.sqlite")):
        print("wrote" if p.stem != "coffee_chain" else "kept ", p)


if __name__ == "__main__":
    main()
