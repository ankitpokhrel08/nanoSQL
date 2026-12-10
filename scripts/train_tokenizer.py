"""Train a BPE tokenizer and report which SQL pieces became single tokens.

    python scripts/train_tokenizer.py                               # SQL corpus, vocab 2048 -> sql_2048
    python scripts/train_tokenizer.py --vocab-size 1024 --name sql_1024
    python scripts/train_tokenizer.py --input data/sql_corpus/train.txt data/nl2sql/bpe_text.txt \
        --vocab-size 4096 --name nl2sql_4096 --specials nl2sql          # M3: SQL + English questions
"""

import argparse
import time
from pathlib import Path

from nanosql.data.nl2sql import SPECIALS as NL2SQL_SPECIALS
from nanosql.paths import TOKENIZER_DIR, artifact
from nanosql.tokenizer.bpe import BPETokenizer

# pieces we'd *like* to be single tokens; the report shows which ones made it
PROBES = [
    "SELECT", " SELECT", " FROM", " WHERE", " JOIN", " ON", " GROUP", " BY", " ORDER", " HAVING", " LIMIT",
    " DESC", " AND", " OR", " IN", " NOT", " EXISTS", " BETWEEN", " LIKE", " AS", " DISTINCT",
    " COUNT", " SUM", " AVG", " MIN", " MAX", " ROUND", "(*)", " >=", " <=", " !=", " =", " (", ")",
    " customers", " orders", " order_items", " products", " customer_id", " order_date", " price",
    " c", ".", " 'Kathmandu'", " 'shipped'", "'2024", " strftime",
    # M3: English question words and the new tables
    " employees", " departments", " salary", " how", " many", " which", " average", " highest", " top",
    " show", " list", " customers", " earn", " department",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", default=["data/sql_corpus/train.txt"], help="files, relative to artifacts/")
    ap.add_argument("--specials", choices=["sql", "nl2sql"], default="sql",
                    help="sql: <|endoftext|> only (M1/M2); nl2sql: + <|schema|> <|question|> <|sql|> (M3)")
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--name", default=None, help="output name (default: sql_<vocab>)")
    ap.add_argument("--max-chars", type=int, default=None, help="train on a prefix only (speed)")
    args = ap.parse_args()
    name = args.name or f"sql_{args.vocab_size}"
    args.out = TOKENIZER_DIR / f"{name}.json"
    args.report = TOKENIZER_DIR / f"{name}_report.md"

    texts = []
    for path in map(artifact, args.input):
        t = path.read_text()
        texts.append("<|endoftext|>".join(t.splitlines()) if "sql_corpus" in str(path) else t)
    text = "<|endoftext|>".join(texts)
    specials = NL2SQL_SPECIALS if args.specials == "nl2sql" else None
    if args.max_chars:
        text = text[: args.max_chars]

    tok = BPETokenizer()
    t0 = time.time()
    tok.train(text, args.vocab_size, verbose=True, special_tokens=specials)
    print(f"trained vocab {tok.vocab_size} in {time.time() - t0:.1f}s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(args.out)
    print(f"saved {args.out}")

    # ---- report
    sample = text[:200_000] if args.specials == "sql" else text[-200_000:]  # M3: measure on the examples
    n_bytes, n_tok = len(sample.encode()), len(tok.encode(sample))
    lines = [f"# Tokenizer report: `{args.out.name}`", "",
             f"- vocab size: {tok.vocab_size}", f"- compression: {n_bytes / n_tok:.2f} bytes/token", ""]
    lines += ["## Probe pieces", "", "| piece | tokens | single? |", "|---|---|---|"]
    for p in PROBES:
        ids = tok.encode(p)
        pieces = " · ".join(repr(tok.decode([i])) for i in ids)
        lines.append(f"| `{p!r}` | {pieces} | {'✅' if len(ids) == 1 else '❌'} |")
    example = text.split("<|endoftext|>")[0]
    lines += ["", "## Example", "", f"`{example}`", "",
              " | ".join(repr(tok.decode([i])) for i in tok.encode(example)), ""]
    lines += ["## Last 30 merges learned", ""] + [f"- {tok.vocab[i]!r}" for i in range(256 + len(tok.merges) - 30, 256 + len(tok.merges))]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + 4 + len(PROBES)]))
    print(f"\nfull report: {args.report}")


if __name__ == "__main__":
    main()
