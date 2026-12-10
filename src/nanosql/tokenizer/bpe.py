"""Byte-level BPE tokenizer.

Papers: Sennrich et al. 2015 (BPE for subwords) · Radford et al. 2019, GPT-2 §2.2 (byte-level BPE)

    tok = BPETokenizer()
    tok.train(text, vocab_size=2048)
    ids = tok.encode("SELECT name FROM customers<|endoftext|>")
    tok.decode(ids)            # -> original string
    tok.save(path); tok = BPETokenizer.load(path)
    tok.train(text, 4096, special_tokens=["<|endoftext|>", "<|schema|>", "<|question|>", "<|sql|>"])  # M3
    tok.eot_id                 # id of <|endoftext|>
    tok.vocab_size             # 256 + len(merges) + len(special_tokens)

Id layout:  0..255 raw bytes | 256.. merges in the order learned | special tokens last.
"""

import json
from collections import Counter
from pathlib import Path

import regex as re

# GPT-2's pre-tokenization pattern (openai/gpt-2 encoder.py). Text is split into chunks first, and merges
# only happen *inside* a chunk, so a token never mixes letters / digits / punctuation, and a single leading
# space stays attached to the word: " dog", " FROM", " >=".
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

SPECIAL_TOKENS = ["<|endoftext|>"]  # default; a tokenizer stores its own list (M3 adds <|schema|> <|question|> <|sql|>)


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) -> new id; dicts keep insertion (= rank) order
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.pattern = re.compile(GPT2_SPLIT_PATTERN)
        self._set_special_split(SPECIAL_TOKENS)
        self._cache: dict[str, list[int]] = {}  # chunk -> ids; SQL repeats the same chunks constantly

    def _set_special_split(self, names) -> None:
        """Special tokens are cut out of the text *before* the regex pre-split, so "<|sql|>" never becomes
        "<", "|", "sql", "|", ">"."""
        self._special_split = re.compile("(" + "|".join(map(re.escape, names)) + ")")

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eot_id(self) -> int:
        return self.special_tokens["<|endoftext|>"]

    # ------------------------------------------------------------------ train
    def train(self, text: str, vocab_size: int, verbose: bool = False, special_tokens: list[str] | None = None) -> None:
        """Learn up to `vocab_size - 256 - len(special_tokens)` merges from `text`.

        Stops early if no pair is left to merge (every chunk is already a single token). With the
        GPT-2 regex our SQL corpus runs out at ~2086 merges.
        """
        specials = list(special_tokens or SPECIAL_TOKENS)
        self._set_special_split(specials)
        num_merges = vocab_size - 256 - len(specials)
        assert num_merges >= 0, "vocab_size must leave room for 256 bytes + special tokens"

        # 1-3. drop special tokens, pre-split into chunks, and count *distinct* chunks.
        # Working on {chunk: frequency} instead of the raw chunk list is what makes this fast:
        # a 20 MB SQL corpus has only a few thousand distinct chunks (" SELECT", " customers", ...).
        chunk_freq = Counter()
        for piece in self._special_split.split(text):
            if piece in specials:
                continue
            chunk_freq.update(self.pattern.findall(piece))
        words = {tuple(chunk.encode("utf-8")): freq for chunk, freq in chunk_freq.items()}

        self.merges, self.vocab = {}, {i: bytes([i]) for i in range(256)}
        for i in range(num_merges):
            # 4a. count adjacent pairs on the *current* state, weighted by chunk frequency
            counts = Counter()
            for w, freq in words.items():
                for pair in zip(w, w[1:]):
                    counts[pair] += freq
            if not counts:
                if verbose:
                    print(f"no pairs left after {i} merges: vocab stops at {256 + i + len(specials)}")
                break

            # 4b. most frequent pair; ties go to the smallest ids, so training is deterministic
            pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
            new_id = 256 + i
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            # 4c. apply the merge everywhere (only chunks that contain both ids can change)
            words = {
                (tuple(merge_pair(list(w), pair, new_id)) if pair[0] in w and pair[1] in w else w): freq
                for w, freq in words.items()
            }
            if verbose and (i + 1) % 200 == 0:
                print(f"merge {i + 1}/{num_merges}: {self.vocab[new_id]!r} x{counts[pair]}")

        # 5. special tokens get the ids after all merges
        self.special_tokens = {tok: 256 + len(self.merges) + j for j, tok in enumerate(specials)}
        self._cache = {}

    # ----------------------------------------------------------------- encode
    def _encode_chunk(self, chunk: str) -> list[int]:
        """Apply learned merges to one chunk, always merging the *earliest learned* pair first.
        That replays training order, so encoding matches what training saw."""
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break  # nothing mergeable left
            ids = merge_pair(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        """Text -> token ids. Special tokens in the text (`<|endoftext|>`, ...) map to their own ids."""
        out = []
        for piece in self._special_split.split(text):
            if piece in self.special_tokens:
                out.append(self.special_tokens[piece])
            elif piece:
                for chunk in self.pattern.findall(piece):
                    out.extend(self._encode_chunk(chunk))
        return out

    # ----------------------------------------------------------------- decode
    def decode(self, ids: list[int]) -> str:
        """Token ids -> text. errors="replace": a model can emit byte sequences that aren't valid UTF-8
        (e.g. half of a Devanagari character)."""
        special = {i: s.encode("utf-8") for s, i in self.special_tokens.items()}
        data = b"".join(self.vocab[i] if i in self.vocab else special[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    # -------------------------------------------------------------- save/load
    def save(self, path) -> None:
        """Merges are stored as an ordered list of [a, b]: position k means new id 256 + k."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "version": 1,
            "pattern": GPT2_SPLIT_PATTERN,
            "merges": [list(p) for p in self.merges],
            "special_tokens": self.special_tokens,
        }))

    @classmethod
    def load(cls, path) -> "BPETokenizer":
        d = json.loads(Path(path).read_text())
        tok = cls()
        for k, (a, b) in enumerate(d["merges"]):
            tok.merges[(a, b)] = 256 + k
            tok.vocab[256 + k] = tok.vocab[a] + tok.vocab[b]
        tok.special_tokens = d["special_tokens"]
        tok._set_special_split(list(tok.special_tokens))
        return tok
