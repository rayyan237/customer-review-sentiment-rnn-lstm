"""Evaluate saved RNN and LSTM weights on the held-out test set."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.dataset import ReviewSentimentDataset
from src.metrics import compute_classification_metrics
from src.models import build_model, sigmoid

SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")


def predict_model(
    model_type: str,
    test_ds: ReviewSentimentDataset,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Load saved .npz checkpoint and run held-out test inference."""
    meta = json.loads((MODELS_DIR / f"{model_type}_meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    model = build_model(
        model_type=model_type,
        vocab_size=meta["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        dropout=cfg["dropout"],
        seed=cfg["seed"],
    )
    npz_data = np.load(MODELS_DIR / f"{model_type}_best.npz")
    model.load_weights({k: npz_data[k] for k in npz_data.files})

    all_probs: list[np.ndarray] = []
    for x_batch, _ in test_ds.iter_batches(batch_size=64, shuffle=False):
        logits, _ = model.forward(x_batch, training=False)
        all_probs.append(sigmoid(logits))

    prob_arr = np.concatenate(all_probs)
    pred_arr = (prob_arr >= 0.5).astype(int)
    labels = test_ds.labels.astype(int)

    metrics = compute_classification_metrics(labels, prob_arr)
    metrics["model_type"] = model_type
    metrics["best_epoch"] = int(meta["best_epoch"])
    metrics["param_count"] = int(meta["param_count"])

    lengths = test_ds.df["token_count"].to_numpy()
    buckets = {
        "short_5_15": lengths <= 15,
        "medium_16_35": (lengths >= 16) & (lengths <= 35),
        "long_36_plus": lengths >= 36,
    }
    length_metrics: dict[str, dict[str, float | int]] = {}
    for name, mask in buckets.items():
        count = int(mask.sum())
        if count > 0:
            sub = compute_classification_metrics(labels[mask], prob_arr[mask])
            length_metrics[name] = {
                "count": count,
                "accuracy": sub["accuracy"],
                "f1": sub["f1"],
            }
    metrics["by_length"] = length_metrics
    return metrics, prob_arr, pred_arr


def plot_curves(history_data: dict[str, object], rnn_metrics: dict[str, object], lstm_metrics: dict[str, object]) -> None:
    """Create training/validation curves and test metric comparison chart."""
    rnn_hist = history_data["rnn"]["history"]
    lstm_hist = history_data["lstm"]["history"]
    epochs = [h["epoch"] for h in rnn_hist]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)

    axes[0].plot(epochs, [h["train_loss"] for h in rnn_hist], "--", color="#d97706", label="RNN Train")
    axes[0].plot(epochs, [h["val_loss"] for h in rnn_hist], "-", color="#d97706", linewidth=2.2, label="RNN Val")
    axes[0].plot(epochs, [h["train_loss"] for h in lstm_hist], "--", color="#2563eb", label="LSTM Train")
    axes[0].plot(epochs, [h["val_loss"] for h in lstm_hist], "-", color="#2563eb", linewidth=2.2, label="LSTM Val")
    axes[0].set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend(fontsize=8.5)

    axes[1].plot(epochs, [h["train_acc"] for h in rnn_hist], "--", color="#d97706", label="RNN Train")
    axes[1].plot(epochs, [h["val_acc"] for h in rnn_hist], "-", color="#d97706", linewidth=2.2, label="RNN Val")
    axes[1].plot(epochs, [h["train_acc"] for h in lstm_hist], "--", color="#2563eb", label="LSTM Train")
    axes[1].plot(epochs, [h["val_acc"] for h in lstm_hist], "-", color="#2563eb", linewidth=2.2, label="LSTM Val")
    axes[1].set_title("Training & Validation Accuracy", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.45, 1.02)
    axes[1].legend(fontsize=8.5)

    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels_disp = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    x = np.arange(len(metric_names))
    width = 0.35
    rnn_vals = [rnn_metrics[m] for m in metric_names]
    lstm_vals = [lstm_metrics[m] for m in metric_names]
    axes[2].bar(x - width / 2, rnn_vals, width, color="#f59e0b", label="Vanilla RNN")
    axes[2].bar(x + width / 2, lstm_vals, width, color="#2563eb", label="LSTM")
    axes[2].set_title("Held-Out Test Comparison", fontsize=12, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels_disp, rotation=15)
    axes[2].set_ylim(0.5, 1.02)
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_curves.png", bbox_inches="tight")
    plt.close(fig)


def select_examples(
    test_ds: ReviewSentimentDataset,
    rnn_probs: np.ndarray,
    rnn_preds: np.ndarray,
    lstm_probs: np.ndarray,
    lstm_preds: np.ndarray,
) -> list[dict[str, object]]:
    """Curate representative test predictions comparing RNN and LSTM."""
    df = test_ds.df.copy()
    df["rnn_prob"] = rnn_probs
    df["rnn_pred"] = rnn_preds
    df["lstm_prob"] = lstm_probs
    df["lstm_pred"] = lstm_preds

    examples: list[dict[str, object]] = []
    used_indices: set[int] = set()

    def add_rows(sub_df, category: str, limit: int) -> None:
        count = 0
        for idx, row in sub_df.iterrows():
            if int(idx) in used_indices:
                continue
            used_indices.add(int(idx))
            examples.append(
                {
                    "category": category,
                    "app_name": str(row["app_name"]),
                    "rating": int(row["rating"]),
                    "true_label": "Positive" if int(row["label"]) == 1 else "Negative",
                    "token_count": int(row["token_count"]),
                    "review_text": str(row["review_text"]),
                    "rnn_pred": "Positive" if int(row["rnn_pred"]) == 1 else "Negative",
                    "rnn_prob_positive": round(float(row["rnn_prob"]), 4),
                    "lstm_pred": "Positive" if int(row["lstm_pred"]) == 1 else "Negative",
                    "lstm_prob_positive": round(float(row["lstm_prob"]), 4),
                }
            )
            count += 1
            if count >= limit:
                break

    lstm_wins = df[(df["lstm_pred"] == df["label"]) & (df["rnn_pred"] != df["label"])].sort_values(
        by="token_count", ascending=False
    )
    add_rows(lstm_wins, "LSTM Correct / RNN Failed", 3)

    both_pos = df[(df["label"] == 1) & (df["lstm_pred"] == 1) & (df["rnn_pred"] == 1)].sort_values(
        by="lstm_prob", ascending=False
    )
    both_neg = df[(df["label"] == 0) & (df["lstm_pred"] == 0) & (df["rnn_pred"] == 0)].sort_values(
        by="lstm_prob", ascending=True
    )
    add_rows(both_pos, "Both Correct (Positive)", 2)
    add_rows(both_neg, "Both Correct (Negative)", 2)

    rnn_wins = df[(df["rnn_pred"] == df["label"]) & (df["lstm_pred"] != df["label"])]
    add_rows(rnn_wins, "RNN Correct / LSTM Failed", 1)

    both_wrong = df[(df["rnn_pred"] != df["label"]) & (df["lstm_pred"] != df["label"])].sort_values(
        by="token_count", ascending=False
    )
    add_rows(both_wrong, "Both Struggled", 2)
    return examples


def main() -> None:
    """Run held-out test evaluation, plot curves, and save example predictions."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_ds = ReviewSentimentDataset(SPLITS_DIR / "test.csv", MODELS_DIR / "vocab.json")

    rnn_metrics, rnn_probs, rnn_preds = predict_model("rnn", test_ds)
    lstm_metrics, lstm_probs, lstm_preds = predict_model("lstm", test_ds)

    history_data = json.loads((RESULTS_DIR / "training_history.json").read_text(encoding="utf-8"))
    plot_curves(history_data, rnn_metrics, lstm_metrics)

    examples = select_examples(test_ds, rnn_probs, rnn_preds, lstm_probs, lstm_preds)
    (RESULTS_DIR / "example_predictions.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")

    metrics_payload = {
        "test_set_size": len(test_ds),
        "rnn": rnn_metrics,
        "lstm": lstm_metrics,
        "training_summary": {
            "rnn": {k: v for k, v in history_data["rnn"].items() if k != "history"},
            "lstm": {k: v for k, v in history_data["lstm"].items() if k != "history"},
        },
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(json.dumps(metrics_payload, indent=2))


if __name__ == "__main__":
    main()
