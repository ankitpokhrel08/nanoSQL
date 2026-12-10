"""M4 step 2: tokenizer v3 (English + SQL), the fast-encoder equivalence check and token statistics.
Run scripts/build_pretrain_text.py first.

    python scripts/train_tokenizer_v3.py      # -> artifacts/tokenizers/v3_8192.json, v3_8192_report.json

Training sample (~95 MB, built from artifacts/data/pretrain/, test questions already removed):
    FineWeb-Edu sample (file 013)   all ~66 MB
    our SQL corpus                  first 10 MB
    Gretel schema + SQL             first 10 MB
    Gretel question + SQL           first  6 MB
    M3 training questions           all  ~1 MB
"""

import argparse
import json
import random
import time

from nanosql.data.nl2sql import SPECIALS
from nanosql.paths import DATA_DIR, TOKENIZER_DIR
from nanosql.tokenizer.bpe import BPETokenizer
from nanosql.tokenizer.fast import to_hf

SRC = DATA_DIR / "pretrain"
PROBES_SQL = ["SELECT", " SELECT", " FROM", " WHERE", " JOIN", " ON", " GROUP", " BY", " ORDER", " HAVING", " LIMIT",
              " DESC", " AND", " OR", " IN", " NOT", " EXISTS", " BETWEEN", " LIKE", " AS", " DISTINCT", " COUNT",
              " SUM", " AVG", " MIN", " MAX", " ROUND", "(*)", " >=", " <=", " !=", " =", " CREATE", " TABLE",
              " INSERT", " INTO", " VALUES", " strftime", " customers", " orders", " order_items", " products",
              " employees", " departments", " salary", " price", " customer_id", " order_date"]
PROBES_EN = [" the", " how", " many", " which", " what", " average", " highest", " lowest", " most", " total",
             " each", " every", " number", " list", " show", " customers", " employees", " department", " revenue",
             " expensive", " cheapest", " recent", " city", " per", " than", " between", " month", " year"]


def docs(name, max_mb=None):
    out, size = [], 0
    path = SRC / name
    lines = path.read_text().splitlines()
    for line in lines:
        t = json.loads(line)["text"] if name.endswith(".jsonl") else line
        out.append(t)
        size += len(t)
        if max_mb and size > max_mb * 1e6:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--check-docs", type=int, default=10_000)
    args = ap.parse_args()
    name = f"v3_{args.vocab_size}"
    parts = {"fineweb": docs("fineweb_sample.jsonl"), "sql_corpus": docs("sql_corpus.txt", 10),
             "gretel_sql": docs("gretel_sql.jsonl", 10), "gretel_qa": docs("gretel_qa.jsonl", 6),
             "m3_questions": docs("m3_questions.txt")}
    text = "<|endoftext|>".join(d for p in parts.values() for d in p)
    report = {"sample_mb": {k: round(sum(map(len, v)) / 1e6, 1) for k, v in parts.items()}}
    print(report)

    tok = BPETokenizer()
    t0 = time.time()
    tok.train(text, args.vocab_size, verbose=True, special_tokens=SPECIALS)
    report["train_seconds"] = round(time.time() - t0)
    report["vocab_size"] = tok.vocab_size
    tok.save(TOKENIZER_DIR / f"{name}.json")
    hf = to_hf(tok)
    print(f"trained vocab {tok.vocab_size} in {report['train_seconds']}s")

    # 1. equivalence: our encoder vs the HF engine on random held-out documents of every kind
    rng = random.Random(0)
    pool = (docs("fineweb_val.jsonl") + docs("sql_corpus.txt")[-20000:] + docs("gretel_sql.jsonl")[-5000:]
            + docs("gretel_qa.jsonl")[-5000:])
    check = rng.sample(pool, args.check_docs)
    t0 = time.time()
    ours = [tok.encode(d) for d in check]
    t_ours = time.time() - t0
    t0 = time.time()
    theirs = [e.ids for e in hf.encode_batch(check)]
    t_hf = time.time() - t0
    bad = [i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b]
    report["equivalence"] = {"docs": len(check), "tokens": sum(map(len, ours)), "mismatches": len(bad),
                             "ours_s": round(t_ours, 1), "hf_s": round(t_hf, 2)}
    print(report["equivalence"])
    assert not bad, f"{len(bad)} docs encode differently, e.g. {check[bad[0]][:200]!r}"

    # 2. compression on held-out text (+ the M3 tokenizer for comparison)
    m3_path = TOKENIZER_DIR / "nl2sql_4096.json"  # M3's tokenizer, for comparison (absent on a fresh Kaggle run)
    m3 = to_hf(BPETokenizer.load(m3_path)) if m3_path.exists() else None
    held = {"english (fineweb val)": "\n".join(docs("fineweb_val.jsonl", 3)),
            "sql (our corpus, held out)": "\n".join(docs("sql_corpus.txt")[-20000:]),
            "gretel sql (held out)": "\n".join(docs("gretel_sql.jsonl")[-3000:]),
            "m3 questions": "\n".join(docs("m3_questions.txt")[:5000])}
    report["tokens_per_char"] = {k: {"v3": round(len(hf.encode(v).ids) / len(v), 3),
                                     "m3_4096": round(len(m3.encode(v).ids) / len(v), 3) if m3 else None}
                                 for k, v in held.items()}

    # 3. how many tokens each pretraining source holds (sets how often P2 repeats its SQL)
    counts = {}
    for k, f in [("fineweb_val", "fineweb_val.jsonl"), ("sql_corpus", "sql_corpus.txt"),
                 ("gretel_sql", "gretel_sql.jsonl"), ("gretel_qa", "gretel_qa.jsonl")]:
        d = docs(f)
        counts[k] = {"docs": len(d), "mb": round(sum(map(len, d)) / 1e6, 1),
                     "tokens_m": round(sum(len(e.ids) + 1 for e in hf.encode_batch(d)) / 1e6, 2)}  # +1: <|endoftext|>
    report["source_tokens"] = counts

    # 4. which pieces are single tokens
    single = lambda ps: {p: len(tok.encode(p)) == 1 for p in ps}
    report["single_sql"], report["single_en"] = single(PROBES_SQL), single(PROBES_EN)
    report["examples"] = {s: [tok.decode([i]) for i in tok.encode(s)] for s in [
        "Which department has the highest average salary?",
        "SELECT d.name, AVG(e.salary) FROM employees e JOIN departments d ON e.department_id = d.id GROUP BY d.name",
        "The mitochondria is the powerhouse of the cell."]}
    report["last_merges"] = [tok.vocab[i].decode("utf-8", "replace") for i in range(tok.vocab_size - 4 - 20, tok.vocab_size - 4)]
    (TOKENIZER_DIR / f"{name}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k not in ("single_sql", "single_en")}, indent=2,
                     ensure_ascii=False))
    for k in ("single_sql", "single_en"):
        print(k, "NOT single:", [p for p, ok in report[k].items() if not ok])


if __name__ == "__main__":
    main()
