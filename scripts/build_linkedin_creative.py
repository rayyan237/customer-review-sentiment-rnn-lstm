"""Generate a clean, light-themed, publication-grade LinkedIn visual (1600x900)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RESULTS_DIR = Path("results")
OUT_PATH = RESULTS_DIR / "linkedin_project_visual.png"
TMP_CHART_PATH = RESULTS_DIR / "_tmp_linkedin_chart.png"

W, H = 1600, 900
BG = (248, 250, 252)         # #F8FAFC
WHITE = (255, 255, 255)      # #FFFFFF
NAVY = (15, 23, 42)          # #0F172A
SLATE_700 = (51, 65, 85)     # #334155
SLATE_500 = (100, 116, 139)  # #64748B
BORDER = (226, 232, 240)     # #E2E8F0
BLUE = (37, 99, 235)         # #2563EB
BLUE_SOFT = (239, 246, 255)  # #EFF6FF
BLUE_BORDER = (191, 219, 254)
AMBER = (217, 119, 6)        # #D97706
AMBER_SOFT = (255, 251, 235) # #FFFBEB
AMBER_BORDER = (253, 230, 138)
EMERALD = (5, 150, 105)      # #059669
EMERALD_SOFT = (236, 253, 245)


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    """Load crisp Windows UI or monospace font."""
    if mono:
        candidates = ["C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"]
    elif bold:
        candidates = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
    else:
        candidates = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_clean_chart(history: dict, metrics: dict) -> Path:
    """Render a minimalist two-panel chart matched to the light card palette."""
    rnn_hist = history["rnn"]["history"]
    lstm_hist = history["lstm"]["history"]
    epochs = [h["epoch"] for h in rnn_hist]

    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans"]
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.9

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.75), dpi=160, gridspec_kw={"height_ratios": [1.0, 1.05]})
    fig.patch.set_facecolor("#FFFFFF")

    # Top panel: Validation Loss
    ax0 = axes[0]
    ax0.set_facecolor("#FFFFFF")
    ax0.plot(epochs, [h["val_loss"] for h in rnn_hist], color="#D97706", linewidth=2.3, marker="o", markersize=3.5, label="Vanilla RNN (Val)")
    ax0.plot(epochs, [h["val_loss"] for h in lstm_hist], color="#2563EB", linewidth=2.6, marker="o", markersize=3.5, label="LSTM (Val)")
    ax0.scatter([6], [rnn_hist[5]["val_loss"]], color="#D97706", s=55, zorder=5)
    ax0.scatter([4], [lstm_hist[3]["val_loss"]], color="#2563EB", s=55, zorder=5)
    ax0.annotate("Best LSTM (E4: 0.41)", xy=(4, lstm_hist[3]["val_loss"]), xytext=(5.5, 0.30),
                 fontsize=8.5, fontweight="bold", color="#1D4ED8",
                 arrowprops=dict(arrowstyle="->", color="#93C5FD", lw=1.2))
    ax0.set_title("Validation Loss Trajectory (18 Epochs)", fontsize=11.5, fontweight="bold", color="#0F172A", loc="left", pad=8)
    ax0.set_ylabel("BCE Loss", fontsize=9.5, color="#475569")
    ax0.set_ylim(0.22, 1.10)
    ax0.set_xticks([1, 4, 8, 12, 15, 18])
    ax0.tick_params(colors="#64748B", labelsize=8.5)
    ax0.grid(axis="y", color="#F1F5F9", linewidth=1.0)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(frameon=False, fontsize=8.8, loc="upper left", ncol=2)

    # Bottom panel: Held-Out Test Metrics
    ax1 = axes[1]
    ax1.set_facecolor("#FFFFFF")
    keys = ["accuracy", "precision", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "F1-Score", "ROC-AUC"]
    rnn_vals = [metrics["rnn"][k] * 100 for k in keys]
    lstm_vals = [metrics["lstm"][k] * 100 for k in keys]
    x = np.arange(len(keys))
    w = 0.34

    bars_r = ax1.bar(x - w / 2, rnn_vals, w, color="#F59E0B", label="Vanilla RNN", zorder=3)
    bars_l = ax1.bar(x + w / 2, lstm_vals, w, color="#2563EB", label="LSTM", zorder=3)

    for b in bars_r:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=8, color="#92400E", fontweight="bold")
    for b in bars_l:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=8, color="#1E40AF", fontweight="bold")

    ax1.set_title("Held-Out Test Benchmark (N = 750, %)", fontsize=11.5, fontweight="bold", color="#0F172A", loc="left", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5, color="#334155", fontweight="bold")
    ax1.set_ylim(75, 96)
    ax1.tick_params(axis="y", colors="#64748B", labelsize=8.5)
    ax1.grid(axis="y", color="#F1F5F9", linewidth=1.0, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.4)
    plt.savefig(TMP_CHART_PATH, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)
    return TMP_CHART_PATH


def build_creative() -> None:
    """Compose the full 1600x900 editorial LinkedIn creative."""
    history = json.loads((RESULTS_DIR / "training_history.json").read_text(encoding="utf-8"))
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))

    chart_path = render_clean_chart(history, metrics)
    chart_img = Image.open(chart_path).convert("RGB")

    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    # Subtle top accent bar
    draw.rectangle([(0, 0), (W, 8)], fill=BLUE)

    # Top badge pill
    draw.rounded_rectangle([(64, 44), (442, 84)], radius=20, fill=BLUE_SOFT, outline=BLUE_BORDER, width=2)
    draw.text((84, 53), "DEEP LEARNING  ·  SEQUENCE MODELING", font=load_font(17, bold=True), fill=BLUE)

    # Right header pill
    draw.rounded_rectangle([(1244, 44), (1536, 84)], radius=20, fill=WHITE, outline=BORDER, width=2)
    draw.text((1268, 53), "4,998 REAL CUSTOMER REVIEWS", font=load_font(16, bold=True), fill=SLATE_700)

    # Headline & Subtitle
    draw.text((64, 108), "Customer Review Sentiment:", font=load_font(48, bold=True), fill=NAVY)
    draw.text((64, 166), "Vanilla RNN vs. LSTM From Scratch", font=load_font(48, bold=True), fill=BLUE)
    draw.text(
        (64, 232),
        "Self-collected Google Play dataset  ·  Identical 70/15/15 splits  ·  Manual NumPy BPTT  ·  Live Vercel Inference",
        font=load_font(21),
        fill=SLATE_500,
    )

    # Left Column Cards (x: 64 to 796)
    rnn_m = metrics["rnn"]
    lstm_m = metrics["lstm"]

    # Card 1: LSTM Winner Card
    c1_y0, c1_y1 = 290, 488
    draw.rounded_rectangle([(64, c1_y0), (796, c1_y1)], radius=20, fill=WHITE, outline=BLUE_BORDER, width=3)
    draw.rounded_rectangle([(64, c1_y0), (78, c1_y1)], radius=6, fill=BLUE)
    draw.text((102, c1_y0 + 22), "LSTM (Long Short-Term Memory)", font=load_font(25, bold=True), fill=NAVY)
    draw.rounded_rectangle([(566, c1_y0 + 20), (772, c1_y0 + 54)], radius=14, fill=EMERALD_SOFT)
    draw.text((584, c1_y0 + 27), "TOP PERFORMER", font=load_font(15, bold=True), fill=EMERALD)

    stats_lstm = [
        ("TEST ACCURACY", f"{lstm_m['accuracy']*100:.2f}%", "+2.40% vs RNN"),
        ("F1-SCORE", f"{lstm_m['f1']*100:.2f}%", "55 FP (vs 73)"),
        ("ROC-AUC", f"{lstm_m['roc_auc']:.4f}", "+0.0500 gain"),
    ]
    sx = 102
    for label, val, sub in stats_lstm:
        draw.text((sx, c1_y0 + 76), label, font=load_font(14, bold=True), fill=SLATE_500)
        draw.text((sx, c1_y0 + 100), val, font=load_font(34, bold=True, mono=True), fill=BLUE)
        draw.text((sx, c1_y0 + 148), sub, font=load_font(15, bold=True), fill=EMERALD)
        sx += 225

    # Card 2: Vanilla RNN Card
    c2_y0, c2_y1 = 510, 672
    draw.rounded_rectangle([(64, c2_y0), (796, c2_y1)], radius=20, fill=WHITE, outline=BORDER, width=2)
    draw.rounded_rectangle([(64, c2_y0), (78, c2_y1)], radius=6, fill=AMBER)
    draw.text((102, c2_y0 + 20), "Basic Vanilla RNN (Baseline)", font=load_font(23, bold=True), fill=NAVY)
    draw.text((560, c2_y0 + 24), "235,153 params · Epoch 6", font=load_font(16), fill=SLATE_500)

    stats_rnn = [
        ("TEST ACCURACY", f"{rnn_m['accuracy']*100:.2f}%"),
        ("F1-SCORE", f"{rnn_m['f1']*100:.2f}%"),
        ("ROC-AUC", f"{rnn_m['roc_auc']:.4f}"),
    ]
    sx = 102
    for label, val in stats_rnn:
        draw.text((sx, c2_y0 + 68), label, font=load_font(14, bold=True), fill=SLATE_500)
        draw.text((sx, c2_y0 + 94), val, font=load_font(30, bold=True, mono=True), fill=AMBER)
        sx += 225

    # Card 3: Key Engineering Insight
    c3_y0, c3_y1 = 694, 814
    draw.rounded_rectangle([(64, c3_y0), (796, c3_y1)], radius=18, fill=BLUE_SOFT, outline=BLUE_BORDER, width=2)
    draw.text((92, c3_y0 + 18), "KEY FINDING ON LONG REVIEWS (36+ TOKENS, N=616)", font=load_font(15, bold=True), fill=BLUE)
    draw.text(
        (92, c3_y0 + 48),
        "LSTM retains delayed complaints after positive openings (83.77% vs 81.17%).",
        font=load_font(19, bold=True),
        fill=NAVY,
    )
    draw.text(
        (92, c3_y0 + 78),
        "Both trained from random init with zero pretrained embeddings or transformers.",
        font=load_font(17),
        fill=SLATE_700,
    )

    # Right Column Card (x: 826 to 1536, y: 290 to 814)
    draw.rounded_rectangle([(826, 290), (1536, 814)], radius=20, fill=WHITE, outline=BORDER, width=2)
    cw, ch = chart_img.size
    target_w = 674
    target_h = int(ch * (target_w / cw))
    if target_h > 496:
        target_h = 496
        target_w = int(cw * (target_h / ch))
    chart_resized = chart_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    cx = 826 + (710 - target_w) // 2
    cy = 290 + (524 - target_h) // 2
    canvas.paste(chart_resized, (cx, cy))

    # Footer Bar
    draw.line([(64, 842), (1536, 842)], fill=BORDER, width=2)
    draw.text(
        (64, 856),
        "Live Demo: customer-review-sentiment-rnn-lstm.vercel.app",
        font=load_font(17, bold=True),
        fill=NAVY,
    )
    draw.text(
        (946, 856),
        "Code & Weights: github.com/rayyan237/customer-review-sentiment-rnn-lstm",
        font=load_font(17),
        fill=SLATE_500,
    )

    canvas.save(OUT_PATH, quality=95)
    TMP_CHART_PATH.unlink(missing_ok=True)
    print(f"Saved LinkedIn creative to {OUT_PATH}")


if __name__ == "__main__":
    build_creative()
