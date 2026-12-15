"""Dataset loading and deterministic tokenization utilities for review sentiment."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN_PATTERN = re.compile(r"[a-z0-9']+|[!?]")


def tokenize(text: str) -> list[str]:
    """Tokenize text identically to dataset preparation and web inference."""
    return TOKEN_PATTERN.findall(str(text).lower())


def encode_text(text: str, token_to_id: dict[str, int], max_seq_len: int) -> list[int]:
    """Convert text to padded/truncated token IDs."""
    unk_id = token_to_id.get("<UNK>", 1)
    pad_id = token_to_id.get("<PAD>", 0)
    tokens = tokenize(text)[:max_seq_len]
    ids = [token_to_id.get(tok, unk_id) for tok in tokens]
    if len(ids) < max_seq_len:
        ids.extend([pad_id] * (max_seq_len - len(ids)))
    return ids


class ReviewSentimentDataset:
    """NumPy-backed dataset wrapping a fixed CSV split for review sentiment."""

    def __init__(self, csv_path: Path | str, vocab_path: Path | str) -> None:
        self.df = pd.read_csv(csv_path)
        vocab_data = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.token_to_id: dict[str, int] = vocab_data["token_to_id"]
        self.max_seq_len: int = int(vocab_data["max_seq_len"])
        self.vocab_size: int = int(vocab_data["vocab_size"])

        encoded = [encode_text(t, self.token_to_id, self.max_seq_len) for t in self.df["review_text"]]
        self.input_ids = np.array(encoded, dtype=np.int64)
        self.labels = self.df["label"].to_numpy(dtype=np.float64)

    def __len__(self) -> int:
        return len(self.df)

    def iter_batches(self, batch_size: int, shuffle: bool = False, rng: np.random.Generator | None = None):
        """Yield (batch_input_ids, batch_labels) trimmed to batch max non-pad length."""
        n = len(self)
        indices = np.arange(n)
        if shuffle:
            if rng is None:
                rng = np.random.default_rng()
            rng.shuffle(indices)

        for start in range(0, n, batch_size):
            batch_idx = indices[start : start + batch_size]
            x_batch = self.input_ids[batch_idx]
            y_batch = self.labels[batch_idx]
            non_pad_lens = (x_batch != 0).sum(axis=1)
            eff_len = max(1, int(non_pad_lens.max()))
            yield x_batch[:, :eff_len], y_batch
