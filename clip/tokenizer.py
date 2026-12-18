"""
Lower-cased BPE text tokenizer for CLIP (Section 2.3).
Brackets sequences with [SOS] and [EOS] tokens at fixed context_length=77.
"""

from functools import lru_cache
import gzip
import html
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union
import torch

try:
    import ftfy
except ImportError:  # pragma: no cover
    ftfy = None


@lru_cache()
def bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(n) for n in cs]))


def basic_clean(text: str) -> str:
    if ftfy is not None:
        text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_pairs(word: Tuple[str, ...]) -> set:
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


def load_bpe_merges(vocab_path: str) -> List[Tuple[str, str]]:
    """
    Loads BPE merge pairs from a `.txt` or `.txt.gz` vocabulary file.
    """
    path = Path(vocab_path)
    if not path.exists():
        raise FileNotFoundError(f"BPE vocabulary file not found: {vocab_path}")

    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            lines = f.read().splitlines()
    else:
        with path.open("r", encoding="utf-8") as f:
            lines = f.read().splitlines()

    start = 1 if lines and lines[0].startswith("#version:") else 0
    merge_lines = lines[start : start + (49152 - 256 - 2)]
    merges: List[Tuple[str, str]] = []
    for line in merge_lines:
        parts = line.split()
        if len(parts) == 2:
            merges.append((parts[0], parts[1]))
    return merges


def download_bpe_vocab(
    dest_path: str = "clip/bpe_simple_vocab_16e6.txt.gz",
    url: str = "https://openaipublic.azureedge.net/clip/bpe_simple_vocab_16e6.txt.gz",
) -> Path:
    """
    Downloads the standard 49,152-vocab BPE merges file to `dest_path`.
    """
    import urllib.request

    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest


def train_bpe_merges(
    texts: Sequence[str],
    num_merges: int = 1000,
) -> List[Tuple[str, str]]:
    """
    Learns lower-cased byte-level BPE merge pairs directly from a text corpus
    (Section 2.3), ready to pass into `SimpleTokenizer(bpe_merges=...)`.
    """
    from collections import Counter

    byte_enc = bytes_to_unicode()
    pat = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]+|[^\s\w]+""",
        re.IGNORECASE,
    )
    word_freqs: Counter[Tuple[str, ...]] = Counter()
    for text in texts:
        cleaned = whitespace_clean(basic_clean(text)).lower()
        for token in re.findall(pat, cleaned):
            encoded = "".join(byte_enc[b] for b in token.encode("utf-8"))
            if encoded:
                word = tuple(encoded[:-1]) + (encoded[-1] + "</w>",)
                word_freqs[word] += 1

    merges: List[Tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts: Counter[Tuple[str, str]] = Counter()
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pair_counts[(word[i], word[i + 1])] += freq
        if not pair_counts:
            break
        best_pair = pair_counts.most_common(1)[0][0]
        merges.append(best_pair)

        first, second = best_pair
        merged_token = first + second
        updated: Counter[Tuple[str, ...]] = Counter()
        for word, freq in word_freqs.items():
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(merged_token)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            updated[tuple(new_word)] += freq
        word_freqs = updated
    return merges


class SimpleTokenizer:
    """
    Lower-cased BPE tokenizer. Accepts a BPE merges list or loads a vocab file
    via `SimpleTokenizer.from_vocab_file(path)`; falls back to byte-level
    tokens with [SOS]/[EOS] bracketing when no merges file is provided.
    """

    def __init__(self, bpe_merges: Optional[Sequence[Tuple[str, str]]] = None):
        merges = () if bpe_merges is None else tuple(bpe_merges)
        self.byte_encoder = bytes_to_unicode()
        vocab = list(self.byte_encoder.values())
        vocab = vocab + [v + "</w>" for v in vocab]
        for merge in merges:
            vocab.append("".join(merge))
        vocab.extend(["<|startoftext|>", "<|endoftext|>"])

        self.encoder: Dict[str, int] = dict(zip(vocab, range(len(vocab))))
        self.decoder: Dict[int, str] = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache: Dict[str, str] = {
            "<|startoftext|>": "<|startoftext|>",
            "<|endoftext|>": "<|endoftext|>",
        }
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]+|[^\s\w]+""",
            re.IGNORECASE,
        )

    @classmethod
    def from_vocab_file(cls, vocab_path: str) -> "SimpleTokenizer":
        return cls(bpe_merges=load_bpe_merges(vocab_path))

    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = get_pairs(word)
        if not pairs:
            return token + "</w>"

        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)

        joined = " ".join(word)
        self.cache[token] = joined
        return joined

    def encode(self, text: str) -> List[int]:
        bpe_tokens: List[int] = []
        cleaned = whitespace_clean(basic_clean(text)).lower()
        for token in re.findall(self.pat, cleaned):
            encoded = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            for bpe_token in self.bpe(encoded).split(" "):
                if bpe_token in self.encoder:
                    bpe_tokens.append(self.encoder[bpe_token])
        return bpe_tokens


_DEFAULT_TOKENIZER = SimpleTokenizer()


def tokenize(
    texts: Union[str, Sequence[str]],
    context_length: int = 77,
    tokenizer: SimpleTokenizer = _DEFAULT_TOKENIZER,
) -> torch.Tensor:
    if isinstance(texts, str):
        texts = [texts]

    sot_token = tokenizer.encoder["<|startoftext|>"]
    eot_token = tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + tokenizer.encode(t) + [eot_token] for t in texts]

    result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            tokens = tokens[:context_length]
            tokens[-1] = eot_token
        result[i, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
    return result
