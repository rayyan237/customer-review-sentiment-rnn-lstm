"""Train Vanilla RNN and LSTM sentiment classifiers from scratch on fixed splits."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.dataset import ReviewSentimentDataset
from src.metrics import compute_classification_metrics
from src.models import AdamOptimizer, bce_with_logits_loss_and_grad, build_model, sigmoid

SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")

CONFIG = {
    "seed": 42,
    "embed_dim": 48,
    "hidden_dim": 64,
    "dropout": 0.30,
    "batch_size": 64,
    "lr": 2.5e-3,
    "weight_decay": 1e-4,
    "epochs": 18,
    "grad_clip": 1.0,
}


def evaluate_split(model, dataset: ReviewSentimentDataset, batch_size: int) -> tuple[float, float, float]:
    """Evaluate model loss, accuracy, and F1 on a dataset split."""
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for x_batch, y_batch in dataset.iter_batches(batch_size=batch_size, shuffle=False):
        logits, _ = model.forward(x_batch, training=False)
        loss, _ = bce_with_logits_loss_and_grad(logits, y_batch)
        total_loss += loss * len(y_batch)
        all_probs.append(sigmoid(logits))
        all_labels.append(y_batch)

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    metrics = compute_classification_metrics(labels, probs)
    avg_loss = total_loss / len(dataset)
    return float(avg_loss), float(metrics["accuracy"]), float(metrics["f1"])


def train_single_model(
    model_type: str,
    train_ds: ReviewSentimentDataset,
    val_ds: ReviewSentimentDataset,
) -> dict[str, object]:
    """Train one architecture from scratch and save the best NumPy weights."""
    rng = np.random.default_rng(CONFIG["seed"])
    model = build_model(
        model_type=model_type,
        vocab_size=train_ds.vocab_size,
        embed_dim=CONFIG["embed_dim"],
        hidden_dim=CONFIG["hidden_dim"],
        dropout=CONFIG["dropout"],
        seed=CONFIG["seed"],
    )
    optimizer = AdamOptimizer(
        model.params,
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
        grad_clip=CONFIG["grad_clip"],
    )

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, float | int]] = []
    start_time = time.perf_counter()

    weights_path = MODELS_DIR / f"{model_type}_best.npz"
    meta_path = MODELS_DIR / f"{model_type}_meta.json"
    param_count = model.param_count()

    for epoch in range(1, CONFIG["epochs"] + 1):
        total_train_loss = 0.0
        train_probs: list[np.ndarray] = []
        train_labels: list[np.ndarray] = []

        for x_batch, y_batch in train_ds.iter_batches(
            batch_size=CONFIG["batch_size"], shuffle=True, rng=rng
        ):
            logits, cache = model.forward(x_batch, training=True)
            loss, dlogits = bce_with_logits_loss_and_grad(logits, y_batch)
            model.backward(dlogits, cache)
            optimizer.step(model.params, model.grads)

            total_train_loss += loss * len(y_batch)
            train_probs.append(sigmoid(logits))
            train_labels.append(y_batch)

        train_loss = total_train_loss / len(train_ds)
        train_metrics = compute_classification_metrics(
            np.concatenate(train_labels), np.concatenate(train_probs)
        )
        val_loss, val_acc, val_f1 = evaluate_split(model, val_ds, CONFIG["batch_size"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(train_loss), 5),
                "train_acc": round(float(train_metrics["accuracy"]), 5),
                "val_loss": round(float(val_loss), 5),
                "val_acc": round(float(val_acc), 5),
                "val_f1": round(float(val_f1), 5),
            }
        )

        improved = (val_f1 > best_val_f1) or (val_f1 == best_val_f1 and val_loss < best_val_loss)
        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            np.savez_compressed(weights_path, **model.get_weights())
            meta = {
                "model_type": model_type,
                "vocab_size": train_ds.vocab_size,
                "max_seq_len": train_ds.max_seq_len,
                "config": CONFIG,
                "best_epoch": best_epoch,
                "best_val_f1": round(best_val_f1, 5),
                "best_val_loss": round(best_val_loss, 5),
                "param_count": param_count,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        print(
            f"[{model_type.upper()}] Epoch {epoch:02d}/{CONFIG['epochs']} | "
            f"train_loss={train_loss:.4f} train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )

    elapsed = round(time.perf_counter() - start_time, 2)
    return {
        "model_type": model_type,
        "param_count": param_count,
        "best_epoch": best_epoch,
        "best_val_f1": round(best_val_f1, 5),
        "best_val_loss": round(best_val_loss, 5),
        "training_seconds": elapsed,
        "checkpoint": str(weights_path),
        "history": history,
    }


def main() -> None:
    """Train both Vanilla RNN and LSTM and save training history."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    vocab_path = MODELS_DIR / "vocab.json"
    train_ds = ReviewSentimentDataset(SPLITS_DIR / "train.csv", vocab_path)
    val_ds = ReviewSentimentDataset(SPLITS_DIR / "val.csv", vocab_path)
    print(f"Training from scratch (pure NumPy BPTT) | train={len(train_ds)} | val={len(val_ds)}")

    rnn_summary = train_single_model("rnn", train_ds, val_ds)
    lstm_summary = train_single_model("lstm", train_ds, val_ds)

    payload = {
        "config": CONFIG,
        "rnn": rnn_summary,
        "lstm": lstm_summary,
    }
    (RESULTS_DIR / "training_history.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved training histories to results/training_history.json")


if __name__ == "__main__":
    main()
