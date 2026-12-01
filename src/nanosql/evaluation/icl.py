"""In-context copying probe: a small version of GPT-3 Fig 1.2 (accuracy vs number of in-context examples K).

Prompt = K copies of an example query that all use the same city, then an open query the model must finish:

    <eot> SELECT name FROM customers WHERE city = 'Pokhara' <sep> ... (K times) ... SELECT name FROM customers WHERE city =

sep = "eot":     <|endoftext|> between the examples (training documents are joined this way)
sep = "newline": "\\n" between the examples (queries inside a bursty training document are joined this way)

Metric: the share of completions that pick the context city, compared with K = 0 (the model's prior for that city).
If the share grows with K, the model copies from its context. Validity is checked on the open query only.
"""

import re

import torch

from nanosql.evaluation.sql_validity import execute

PREFIX = "SELECT name FROM customers WHERE city ="
CITY = re.compile(r"\s*'([^']*)'")


def build_prompt(tok, city: str, k: int, sep: str = "eot") -> list[int]:
    example = tok.encode(f"{PREFIX} '{city}'")
    sep_ids = [tok.eot_id] if sep == "eot" else tok.encode("\n")
    ids = [tok.eot_id]
    for _ in range(k):
        ids += example + sep_ids
    return ids + tok.encode(PREFIX)


@torch.no_grad()
def complete_many(model, tok, device, prompt: list[int], n: int, max_new: int = 40, temperature: float = 1.0,
                  top_k: int | None = 50) -> list[str]:
    """n sampled completions of one prompt, cut at <|endoftext|> or a newline (both end a query)."""
    idx = torch.tensor([prompt] * n, dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new, temperature=temperature, top_k=top_k, stop_token=tok.eot_id)
    comps = []
    for row in out[:, len(prompt):].tolist():
        if tok.eot_id in row:
            row = row[: row.index(tok.eot_id)]
        comps.append(tok.decode(row).split("\n")[0])
    return comps


def city_sweep(model, tok, device, con, cities: list[str], ks=(0, 1, 2, 4, 8), n: int = 200,
               sep: str = "eot") -> dict:
    """For each K and context city: share of completions that pick that city, plus validity.
    K = 0 has no context, so its 'pick rate' for a city is the model's prior for that city."""
    rows = []
    for k in ks:
        for city in cities:
            comps = complete_many(model, tok, device, build_prompt(tok, city, k, sep), n)
            picks = [m.group(1) if (m := CITY.match(c)) else None for c in comps]
            valid = sum(execute(con, PREFIX + c)[0] for c in comps)
            rows.append({"k": k, "city": city, "pick_rate": picks.count(city) / n, "valid_rate": valid / n,
                         "examples": comps[:3]})
    summary = {}
    for k in ks:
        r = [x for x in rows if x["k"] == k]
        summary[k] = {"pick_rate": sum(x["pick_rate"] for x in r) / len(r),
                      "valid_rate": sum(x["valid_rate"] for x in r) / len(r),
                      "min": min(x["pick_rate"] for x in r), "max": max(x["pick_rate"] for x in r)}
    return {"sep": sep, "n": n, "cities": cities, "summary": summary, "rows": rows}
