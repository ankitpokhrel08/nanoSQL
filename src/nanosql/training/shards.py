"""M4 pretraining data: random windows from pre-encoded uint16 token shards, mixed by weight.

    b = MixBatcher({"fineweb_000.bin+fineweb_001.bin": 0.85, "sql_corpus.bin": 0.10, "gretel_qa.bin": 0.05}, shard_dir,
                   block_size=512, batch_size=32, device="cuda", seed=0)
    x, y = b.get()                     # (32, 512) inputs and next-token targets

Each batch row first picks a source with probability = its weight, then a random window inside it. So the mix is
exact in expectation however big each source is: a 6M-token SQL source with weight 0.10 is simply read again and
again (repeated) while 1.9B tokens of English are mostly read once. Several files joined by "+"
("fineweb_000.bin+fineweb_001.bin") are one source; a window comes from each file in proportion to its length.

Shards come from scripts/encode_pretrain.py. find_shard_dir() looks in artifacts/ first, then in the outputs of
other Kaggle kernels mounted under /kaggle/input/ (kaggle/run.py --kernel-source).
"""

from pathlib import Path

import numpy as np
import torch

from nanosql.paths import DATA_DIR

SHARDS = DATA_DIR / "pretrain" / "tokens"


def find_shard_dir() -> Path:
    if (SHARDS / "meta.json").exists():
        return SHARDS
    # another kernel's output is mounted at /kaggle/input/notebooks/<owner>/<kernel>/ (older layout: /kaggle/input/<kernel>/)
    for meta in sorted(Path("/kaggle/input").glob("**/artifacts/data/pretrain/tokens/meta.json")):
        return meta.parent
    raise FileNotFoundError(f"no token shards in {SHARDS} or /kaggle/input/*/: run scripts/encode_pretrain.py")


def encode_lines(path: Path, tok_path: Path, out: Path) -> Path:
    """A text file with one document per line (e.g. the held-out SQL queries) -> a shard, for a val loss."""
    from nanosql.tokenizer.bpe import BPETokenizer
    from nanosql.tokenizer.fast import to_hf

    tok = BPETokenizer.load(tok_path)
    ids = []
    for e in to_hf(tok).encode_batch([x for x in Path(path).read_text().splitlines() if x.strip()]):
        ids += e.ids + [tok.eot_id]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.array(ids, dtype=np.uint16).tofile(out)
    return out


class MixBatcher:
    def __init__(self, mix: dict, shard_dir: Path, block_size: int, batch_size: int, device: str, seed: int = 0):
        """mix: {file, or files joined by "+": weight}. Weights are normalised to sum to 1."""
        self.T, self.B, self.device = block_size, batch_size, device
        self.sources = []
        for files, w in mix.items():
            files = files.split("+")
            arrs = [np.memmap(Path(shard_dir) / f, dtype=np.uint16, mode="r") for f in files]
            assert all(len(a) > block_size + 1 for a in arrs), f"shard shorter than block_size: {files}"
            sizes = np.array([len(a) - block_size - 1 for a in arrs], dtype=np.float64)
            self.sources.append((arrs, sizes / sizes.sum(), w))
        total = sum(w for *_, w in self.sources)
        self.p = np.array([w / total for *_, w in self.sources])
        self.rng = np.random.default_rng(seed)

    def tokens(self) -> list[int]:
        return [sum(len(a) for a in arrs) for arrs, _, _ in self.sources]

    def get(self):
        T = self.T
        rows = []
        for s in self.rng.choice(len(self.sources), size=self.B, p=self.p):
            arrs, file_p, _ = self.sources[s]
            a = arrs[self.rng.choice(len(arrs), p=file_p)]
            i = int(self.rng.integers(len(a) - T - 1))
            rows.append(a[i : i + T + 1].astype(np.int64))
        xy = torch.from_numpy(np.stack(rows))
        x, y = xy[:, :-1].contiguous(), xy[:, 1:].contiguous()
        if self.device == "cuda":
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)

    def state(self) -> dict:
        return self.rng.bit_generator.state

    def set_state(self, s: dict) -> None:
        self.rng.bit_generator.state = s
