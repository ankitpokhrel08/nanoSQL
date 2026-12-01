"""Bursty documents: several related queries in one document (Chan et al. 2022).

Chan et al. found that in-context learning appears when the training data is *bursty*: things that show up once in
a document tend to show up again in the same document, so looking back at the context pays off. Our M1 corpus has
one query per document, so the context before a query never helps predict it, and the model has no reason to learn
to copy.

    docs, stats = make_bursty_docs(queries, frac=0.3, city_share=0.5, seed=0)

A bursty document is 3-5 queries separated by newlines, and comes in one of two kinds:
    city:  queries that filter on a city, all rewritten to the *same* city (sampled with replacement from the
           ~8% of queries with exactly one city literal, so each one can be reused with a different city)
    table: queries whose main (FROM) table is the same, taken from the corpus without replacement
Every other document is one query, as in M1. Documents are written separated by a blank line (doc_format="docs").
"""

import random
import re
from collections import defaultdict

CITY_RE = re.compile(r"'(Dharan|Biratnagar|Butwal|Lalitpur|Bhaktapur|Kathmandu|Pokhara|Chitwan)'")
CITIES = ["Dharan", "Biratnagar", "Butwal", "Lalitpur", "Bhaktapur", "Kathmandu", "Pokhara", "Chitwan"]
FROM_RE = re.compile(r"\bFROM (\w+)")


def main_table(sql: str) -> str:
    m = FROM_RE.search(sql)
    return m.group(1) if m else "?"


def set_city(sql: str, city: str) -> str:
    return CITY_RE.sub(f"'{city}'", sql)


def make_bursty_docs(queries: list[str], frac: float = 0.3, city_share: float = 0.5, k_range=(3, 5),
                     seed: int = 0) -> tuple[list[str], dict]:
    """frac = target share of documents that are bursty; city_share = share of bursty docs that are city docs."""
    rng = random.Random(seed)
    qs = list(queries)
    rng.shuffle(qs)
    city_pool = [q for q in qs if len(CITY_RE.findall(q)) == 1]

    # Plan the document counts so that bursty / all = frac, with every query used once (city docs reuse the pool).
    # B bursty docs, of which (1 - city_share) * B are table docs consuming ~avg_k queries each; S single docs:
    #   (1 - city_share) * B * avg_k + S = len(qs)   and   B / (B + S) = frac
    avg_k = sum(k_range) / 2
    b = len(qs) / ((1 - city_share) * avg_k + (1 - frac) / frac)
    n_table = round((1 - city_share) * b)
    n_city = round(city_share * b)

    by_table = defaultdict(list)
    for q in qs:
        by_table[main_table(q)].append(q)
    tables = list(by_table)
    docs = []
    for _ in range(n_table):
        t = rng.choices(tables, weights=[len(by_table[x]) for x in tables])[0]
        k = min(rng.randint(*k_range), len(by_table[t]))
        if k:
            docs.append("\n".join(by_table[t].pop() for _ in range(k)))
    for _ in range(n_city):
        city = rng.choice(CITIES)
        docs.append("\n".join(set_city(rng.choice(city_pool), city) for _ in range(rng.randint(*k_range))))
    singles = [q for t in tables for q in by_table[t]]  # whatever the table docs didn't consume
    docs += singles
    rng.shuffle(docs)
    stats = {"docs": len(docs), "bursty_docs": n_table + n_city, "city_docs": n_city, "table_docs": n_table,
             "single_docs": len(singles), "bursty_frac": (n_table + n_city) / len(docs),
             "queries": sum(d.count("\n") + 1 for d in docs), "city_pool": len(city_pool)}
    return docs, stats


def write_docs(docs: list[str], path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(docs) + "\n")
