"""Execution voting (M6), free of torch so the hosted app can use it with llama.cpp."""


def vote(con, cands: list[str], run) -> str:
    """Run every candidate, drop the ones that error, and return one from the largest group that returns the same
    rows. Ties go to the earliest candidate (cands[0] is the greedy answer). None run: greedy.
    run(con, sql) -> (ok, rows)."""
    groups = {}
    for c in cands:
        ok, res = run(con, c)
        if ok:
            key = tuple(sorted(map(repr, res)))
            groups.setdefault(key, []).append(c)
    if not groups:
        return cands[0]
    best = max(groups.values(), key=len)  # max keeps the first of equal-sized groups: insertion order = earliest
    return best[0]
