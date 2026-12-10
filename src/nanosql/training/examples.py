"""Training on (schema, question, SQL) examples with loss masking (M3).

Pretraining (M1/M2) cuts a continuous token stream into random windows, and every position is a target. Here each
example is a prompt (schema + question) followed by the answer (SQL), and we only want to be graded on the answer:

    tokens   <eot> <|schema|> customers(...) ... <|question|> top 10 by salary <|sql|> SELECT * ... <eot>
    targets   -100   -100       -100          ...    -100     -100 ... -100   -100    SELECT  * ... <eot>
                                                                                  ^ first counted target: predicting
                                                                                    the first SQL token from <|sql|>

F.cross_entropy skips targets equal to -100 (ignore_index), so masked positions add nothing to the loss or the
gradient. Without masking (E2), the model also spends capacity learning to predict the schema (identical in every
example) and the question.

Batches hold whole examples, one per row, padded to the longest in the batch. Padding targets are -100 too, and
causal attention means a row's padding (always at the end) can't affect its real tokens.
"""

import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch

from nanosql.data.nl2sql import format_prompt, schema_text
from nanosql.paths import DB_PATH

IGNORE = -100


def encode_example(tok, schema: str, question: str, sql: str) -> tuple[list[int], int]:
    """-> (token ids, prompt length). The prompt ends with the special token <|sql|>, so encoding prompt and SQL
    separately gives exactly the same ids as encoding the joined text (no BPE merge crosses a special token)."""
    prompt = [tok.eot_id] + tok.encode(format_prompt(schema, question))
    return prompt + tok.encode(sql) + [tok.eot_id], len(prompt)


def make_batch(seqs: list[list[int]], prompt_lens: list[int], pad_id: int, mask_prompt: bool = True):
    """Pad to the longest sequence; x = tokens[:-1], y = tokens[1:] with masked targets set to IGNORE.
    Target y[j] predicts token j+1; the SQL starts at index prompt_len, so y[j] counts iff j >= prompt_len - 1."""
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L - 1), pad_id, dtype=torch.long)
    y = torch.full((len(seqs), L - 1), IGNORE, dtype=torch.long)
    for r, (s, p) in enumerate(zip(seqs, prompt_lens)):
        t = torch.tensor(s, dtype=torch.long)
        x[r, : len(s) - 1] = t[:-1]
        y[r, : len(s) - 1] = t[1:]
        if mask_prompt:
            y[r, : p - 1] = IGNORE
    return x, y


def tokenize_examples(path: Path, tok, tok_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """jsonl of {question, sql, ...} -> (flat ids, offsets, prompt lengths), cached next to the file as .npz."""
    cache = path.with_name(f"{path.stem}.{tok_path.stem}.npz")
    if cache.exists() and cache.stat().st_mtime > max(path.stat().st_mtime, tok_path.stat().st_mtime):
        d = np.load(cache)
        return d["ids"], d["offsets"], d["prompt_lens"]
    print(f"tokenizing {path} -> {cache.name}")
    t0 = time.time()
    schema = schema_text(sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True))
    ids, offsets, plens = [], [0], []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        seq, p = encode_example(tok, schema, r["question"], r["sql"])
        ids.extend(seq)
        offsets.append(len(ids))
        plens.append(p)
    ids, offsets, plens = np.array(ids, np.uint16), np.array(offsets, np.int64), np.array(plens, np.int32)
    np.savez(cache, ids=ids, offsets=offsets, prompt_lens=plens)
    print(f"  {len(plens):,} examples, {len(ids):,} tokens in {time.time() - t0:.0f}s")
    return ids, offsets, plens


class ExampleBatcher:
    """Random whole examples per batch (same interface as pretrain.Batcher: .get() -> x, y on device)."""

    def __init__(self, data, block_size: int, batch_size: int, device: str, pad_id: int, mask_prompt: bool = True):
        self.ids, self.offsets, self.plens = data
        self.B, self.device, self.pad_id, self.mask = batch_size, device, pad_id, mask_prompt
        longest = int(np.diff(self.offsets).max())
        assert longest - 1 <= block_size, f"an example has {longest} tokens > block_size + 1 ({block_size + 1})"

    def __len__(self):
        return len(self.plens)

    def get(self):
        ix = torch.randint(len(self.plens), (self.B,)).tolist()
        seqs = [self.ids[self.offsets[i] : self.offsets[i + 1]].astype(np.int64).tolist() for i in ix]
        x, y = make_batch(seqs, [int(self.plens[i]) for i in ix], self.pad_id, self.mask)
        if self.device == "cuda":
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)
