"""Export trained NumPy weights, vocab, and evaluation metrics for Vercel web app."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
DATA_DIR = Path("data")
WEB_DATA_DIR = Path("web/src/data")
WEB_PUBLIC_DATA_DIR = Path("web/public/data")


def export_model_bundle(model_type: str, decimals: int = 5) -> dict[str, object]:
    """Extract weights from saved .npz + metadata JSON."""
    meta = json.loads((MODELS_DIR / f"{model_type}_meta.json").read_text(encoding="utf-8"))
    npz_data = np.load(MODELS_DIR / f"{model_type}_best.npz")
    weights = {k: np.round(npz_data[k], decimals).tolist() for k in npz_data.files}
    return {
        "model_type": meta["model_type"],
        "vocab_size": int(meta["vocab_size"]),
        "max_seq_len": int(meta["max_seq_len"]),
        "embed_dim": int(meta["config"]["embed_dim"]),
        "hidden_dim": int(meta["config"]["hidden_dim"]),
        "weights": weights,
    }


def main() -> None:
    """Write model_weights.json and dashboard_data.json for the Next.js frontend."""
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    WEB_PUBLIC_DATA_DIR.mkdir(parents=True, exist_ok=True)

    vocab_data = json.loads((MODELS_DIR / "vocab.json").read_text(encoding="utf-8"))
    rnn_export = export_model_bundle("rnn")
    lstm_export = export_model_bundle("lstm")

    weights_bundle = {
        "max_seq_len": vocab_data["max_seq_len"],
        "token_to_id": vocab_data["token_to_id"],
        "rnn": rnn_export,
        "lstm": lstm_export,
    }
    weights_path = WEB_PUBLIC_DATA_DIR / "model_weights.json"
    weights_path.write_text(json.dumps(weights_bundle, separators=(",", ":")), encoding="utf-8")

    dashboard_bundle = {
        "collection_metadata": json.loads((DATA_DIR / "raw/collection_metadata.json").read_text(encoding="utf-8")),
        "dataset_summary": json.loads((DATA_DIR / "processed/dataset_summary.json").read_text(encoding="utf-8")),
        "training_history": json.loads((RESULTS_DIR / "training_history.json").read_text(encoding="utf-8")),
        "metrics": json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8")),
        "example_predictions": json.loads((RESULTS_DIR / "example_predictions.json").read_text(encoding="utf-8")),
    }
    dashboard_path = WEB_DATA_DIR / "dashboard_data.json"
    dashboard_path.write_text(json.dumps(dashboard_bundle, indent=2), encoding="utf-8")

    size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2)
    print(f"Exported web weights to {weights_path} ({size_mb} MB)")
    print(f"Exported dashboard data to {dashboard_path}")


if __name__ == "__main__":
    main()
