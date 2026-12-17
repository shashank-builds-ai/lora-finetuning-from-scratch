"""Character-level tokenizer built from the characters in a corpus."""

from __future__ import annotations

import numpy as np


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))
        if not chars:
            raise ValueError("cannot build a tokenizer from empty text")
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> np.ndarray:
        unknown = [ch for ch in text if ch not in self.stoi]
        if unknown:
            raise ValueError(f"characters not in vocabulary: {sorted(set(unknown))!r}")
        return np.array([self.stoi[ch] for ch in text], dtype=np.int64)

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)
