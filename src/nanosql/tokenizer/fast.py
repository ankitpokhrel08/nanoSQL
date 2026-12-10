"""Our trained BPE merges, run by Hugging Face `tokenizers` (Rust) for bulk encoding only (M4: ~1B tokens).

    hf = to_hf(BPETokenizer.load(path))
    ids = [e.ids for e in hf.encode_batch(texts)]       # same ids as tok.encode(text), ~100x faster

Nothing is learned here: the merges, their order and the pre-split regex are ours; this is only a faster engine for
the same algorithm. tests/test_tokenizer_v3.py checks the ids are identical to BPETokenizer.encode.

Two translation details:
  - HF's byte-level BPE writes each byte as a printable character (GPT-2's bytes_to_unicode table: byte 32 (space)
    is "Ġ", ...). Our vocab holds raw bytes, so every token is translated into that alphabet. Ids are unchanged.
  - Pre-tokenization: first our GPT-2 regex splits the text into chunks (Split, "isolated" keeps every piece),
    then ByteLevel only maps bytes to characters (use_regex=False: it must not split a second time).
"""

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

from nanosql.tokenizer.bpe import BPETokenizer


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's table: printable bytes map to themselves, the other 68 bytes to unused code points from 256 up."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def to_hf(tok: BPETokenizer) -> Tokenizer:
    b2u = bytes_to_unicode()
    s = lambda i: "".join(b2u[b] for b in tok.vocab[i])
    vocab = {s(i): i for i in tok.vocab}
    merges = [(s(a), s(b)) for a, b in tok.merges]  # dict order = learning order = merge priority
    hf = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    hf.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(tok.pattern.pattern), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    hf.decoder = decoders.ByteLevel()
    specials = sorted(tok.special_tokens, key=tok.special_tokens.get)
    hf.add_special_tokens(specials)
    got = {t: hf.token_to_id(t) for t in specials}
    assert got == tok.special_tokens, f"special token ids differ: {got} vs {tok.special_tokens}"
    return hf
