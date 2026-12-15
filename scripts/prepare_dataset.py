"""Clean raw customer reviews, create fixed splits, and build train-only vocab."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RAW_CSV_PATH = Path("data/raw/customer_reviews_raw.csv")
PROCESSED_DIR = Path("data/processed")
SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("models")

RANDOM_SEED = 42
MIN_TOKENS = 5
MAX_SEQ_LEN = 80
MIN_WORD_FREQ = 2
MAX_VOCAB_SIZE = 6000

TOKEN_PATTERN = re.compile(r"[a-z0-9']+|[!?]")


def tokenize(text: str) -> list[str]:
    """Tokenize customer review text deterministically (shared with web inference)."""
    return TOKEN_PATTERN.findall(text.lower())


def clean_text(text: str) -> str:
    """Normalize whitespace and remove URLs/HTML entities."""
    text = re.sub(r"https?://\S+", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_vocab(texts: list[str], min_freq: int = MIN_WORD_FREQ, max_size: int = MAX_VOCAB_SIZE) -> dict[str, int]:
    """Construct token-to-id dictionary strictly from the training split."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize(text))

    vocab: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for token, freq in counter.most_common():
        if freq < min_freq:
            continue
        if len(vocab) >= max_size:
            break
        vocab[token] = len(vocab)
    return vocab


def prepare_dataset() -> None:
    """Run cleaning, balancing, stratified splitting, and vocab construction."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_CSV_PATH)
    raw_count = len(df)

    df["review_text"] = df["review_text"].astype(str).map(clean_text)
    df["norm_key"] = df["review_text"].str.lower()
    df = df.drop_duplicates(subset=["norm_key"]).copy()
    after_dedup_count = len(df)

    # Keep only ASCII-heavy English reviews with sufficient token length
    df["token_count"] = df["review_text"].map(lambda t: len(tokenize(t)))
    df = df[df["token_count"] >= MIN_TOKENS].copy()
    df = df[df["review_text"].map(lambda t: sum(ch.isascii() for ch in t) / max(len(t), 1) >= 0.90)].copy()
    after_filter_count = len(df)

    # Map ratings: 1-2 -> 0 (Negative), 4-5 -> 1 (Positive)
    df = df[df["rating"].isin([1, 2, 4, 5])].copy()
    df["label"] = df["rating"].map(lambda r: 1 if r >= 4 else 0)

    # Balance classes deterministically
    neg_df = df[df["label"] == 0]
    pos_df = df[df["label"] == 1]
    min_class_count = min(len(neg_df), len(pos_df))
    neg_bal = neg_df.sample(n=min_class_count, random_state=RANDOM_SEED)
    pos_bal = pos_df.sample(n=min_class_count, random_state=RANDOM_SEED)
    balanced_df = (
        pd.concat([neg_bal, pos_bal], ignore_index=True)
        .sample(frac=1.0, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )

    cols = ["review_hash", "app_name", "rating", "label", "review_text", "token_count", "review_date"]
    balanced_df = balanced_df[cols]
    balanced_df.to_csv(PROCESSED_DIR / "customer_reviews_clean.csv", index=False)

    # Stratified 70 / 15 / 15 split (pure NumPy/pandas)
    rng = np.random.default_rng(RANDOM_SEED)
    train_parts, val_parts, test_parts = [], [], []
    for _, grp in balanced_df.groupby("label", sort=True):
        idx = rng.permutation(len(grp))
        n_total = len(grp)
        n_train = int(round(0.70 * n_total))
        n_val = int(round(0.15 * n_total))
        train_parts.append(grp.iloc[idx[:n_train]])
        val_parts.append(grp.iloc[idx[n_train : n_train + n_val]])
        test_parts.append(grp.iloc[idx[n_train + n_val :]])

    train_df = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=RANDOM_SEED)
    val_df = pd.concat(val_parts, ignore_index=True).sample(frac=1.0, random_state=RANDOM_SEED)
    test_df = pd.concat(test_parts, ignore_index=True).sample(frac=1.0, random_state=RANDOM_SEED)

    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / "val.csv", index=False)
    test_df.to_csv(SPLITS_DIR / "test.csv", index=False)

    vocab = build_vocab(train_df["review_text"].tolist())
    vocab_payload = {
        "max_seq_len": MAX_SEQ_LEN,
        "min_word_freq": MIN_WORD_FREQ,
        "vocab_size": len(vocab),
        "token_to_id": vocab,
    }
    (MODELS_DIR / "vocab.json").write_text(json.dumps(vocab_payload, indent=2), encoding="utf-8")

    summary = {
        "random_seed": RANDOM_SEED,
        "raw_count": int(raw_count),
        "after_deduplication": int(after_dedup_count),
        "after_length_and_ascii_filter": int(after_filter_count),
        "balanced_total": int(len(balanced_df)),
        "class_balance": {
            "negative_0": int((balanced_df["label"] == 0).sum()),
            "positive_1": int((balanced_df["label"] == 1).sum()),
        },
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "token_length_stats": {
            "min": int(balanced_df["token_count"].min()),
            "median": float(balanced_df["token_count"].median()),
            "mean": round(float(balanced_df["token_count"].mean()), 2),
            "p90": float(balanced_df["token_count"].quantile(0.90)),
            "max": int(balanced_df["token_count"].max()),
        },
        "vocab_size": len(vocab),
        "max_seq_len": MAX_SEQ_LEN,
        "apps_breakdown": balanced_df["app_name"].value_counts().to_dict(),
    }
    (PROCESSED_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    prepare_dataset()
