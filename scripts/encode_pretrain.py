"""M4 step 3: encode the pretraining text into flat uint16 token shards (runs on Kaggle: ~3.5 GB of shards).
Run scripts/build_pretrain_text.py and scripts/train_tokenizer_v3.py first.

    python scripts/encode_pretrain.py                   # Kaggle: downloads FineWeb-Edu files 000 + 001
    python scripts/encode_pretrain.py --groups 2        # local smoke test: stream 2 row groups per file

Writes artifacts/data/pretrain/tokens/:
    fineweb_000.bin, fineweb_001.bin    English training text (~0.87B tokens each)
    fineweb_val.bin                     English validation (FineWeb-Edu file 013, never trained on)
    sql_corpus.bin, gretel_sql.bin, gretel_qa.bin    SQL sources for the P2 mix
    meta.json                           token counts, the tokenizer's hash, leak-scan results

Every shard is one long stream: doc, <|endoftext|>, doc, <|endoftext|>, ... read with np.memmap(dtype=uint16)
(8192 ids fit in 16 bits). The training text is scanned for test questions document by document as it's encoded;
a document that contains one is dropped (same rule as step 1).
"""

import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from nanosql.data.pretrain_text import (FINEWEB, FINEWEB_TRAIN_FILES, drop_leaks, fineweb_docs, num_row_groups,
                                        question_patterns, test_questions)
from nanosql.paths import DATA_DIR, TOKENIZER_DIR
from nanosql.tokenizer.bpe import BPETokenizer
from nanosql.tokenizer.fast import to_hf

SRC = DATA_DIR / "pretrain"
OUT = SRC / "tokens"
TOK = TOKENIZER_DIR / "v3_8192.json"
_W = {}  # per-worker state: tokenizer, patterns


def _init():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # one process per core instead
    tok = BPETokenizer.load(TOK)
    _W.update(hf=to_hf(tok), eot=tok.eot_id, pats=question_patterns(test_questions()))


def encode(texts) -> np.ndarray:
    ids = []
    for e in _W["hf"].encode_batch(texts):
        ids.extend(e.ids)
        ids.append(_W["eot"])
    return np.array(ids, dtype=np.uint16)


def _row_group(job):
    """Worker: one row group (1000 docs) -> (tokens, docs in, docs kept, hits)."""
    file, g, local_dir = job
    docs = list(fineweb_docs(file, [g], local_dir))
    hits = {}
    kept = drop_leaks(docs, _W["pats"], hits)
    return encode(kept), len(docs), len(kept), hits


def write_fineweb(file, groups, local_dir, workers) -> dict:
    out, stats = OUT / f"fineweb_{file[:3]}.bin", {"docs": 0, "kept": 0, "tokens": 0, "hits": {}}
    t0 = time.time()
    with open(out, "wb") as f, Pool(workers, initializer=_init) as pool:
        for i, (arr, n, k, hits) in enumerate(pool.imap(_row_group, [(file, g, local_dir) for g in groups])):
            arr.tofile(f)
            stats["docs"] += n
            stats["kept"] += k
            stats["tokens"] += len(arr)
            for q, c in hits.items():
                stats["hits"][q] = stats["hits"].get(q, 0) + c
            if i % 50 == 0:
                print(f"{out.name}: group {i}/{len(groups)} | {stats['tokens'] / 1e6:.0f}M tokens | "
                      f"{time.time() - t0:.0f}s", flush=True)
    return stats


def read_docs(name):
    lines = (SRC / name).read_text().splitlines()
    return [json.loads(x)["text"] for x in lines] if name.endswith(".jsonl") else lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=None, help="row groups per file (default all); streams, no download")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _init()
    meta = {"tokenizer": TOK.name, "tokenizer_sha256": hashlib.sha256(TOK.read_bytes()).hexdigest()[:16],
            "dtype": "uint16", "vocab_size": BPETokenizer.load(TOK).vocab_size, "shards": {}}

    # small sources: already leak-filtered in step 1
    for name, src in [("fineweb_val", "fineweb_val.jsonl"), ("sql_corpus", "sql_corpus.txt"),
                      ("gretel_sql", "gretel_sql.jsonl"), ("gretel_qa", "gretel_qa.jsonl")]:
        docs = read_docs(src)
        arr = encode(docs)
        arr.tofile(OUT / f"{name}.bin")
        meta["shards"][name] = {"docs": len(docs), "tokens": len(arr)}
        print(name, meta["shards"][name], flush=True)

    # FineWeb-Edu training files: download (Kaggle) or stream a few row groups (local smoke test)
    local_dir = None
    if args.groups is None:
        from huggingface_hub import hf_hub_download

        local_dir = Path("/kaggle/temp/fineweb") if Path("/kaggle/temp").exists() else SRC / "raw"
        repo, sub = FINEWEB.split("/", 1)[1].split("/sample/")
        for f in FINEWEB_TRAIN_FILES:
            t0 = time.time()
            hf_hub_download(repo, f"sample/{sub}/{f}", repo_type="dataset", local_dir=local_dir)
            print(f"downloaded {f} in {time.time() - t0:.0f}s", flush=True)
        local_dir = local_dir / "sample" / sub
    for f in FINEWEB_TRAIN_FILES:
        n = args.groups or num_row_groups(f)
        meta["shards"][f"fineweb_{f[:3]}"] = write_fineweb(f, list(range(n)), local_dir, args.workers)
        print(f, meta["shards"][f"fineweb_{f[:3]}"], flush=True)

    meta["train_english_tokens"] = sum(s["tokens"] for k, s in meta["shards"].items() if k[-3:].isdigit())
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
