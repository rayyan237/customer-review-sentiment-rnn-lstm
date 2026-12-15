"""Generate a 10-slide PowerPoint presentation (.pptx) with speaker notes."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

OUT_DIR = Path("presentation")
RESULTS_DIR = Path("results")
DATA_DIR = Path("data")

NAVY = RGBColor(15, 23, 42)
BLUE = RGBColor(37, 99, 235)
AMBER = RGBColor(217, 119, 6)
SLATE = RGBColor(71, 85, 105)
DARK = RGBColor(30, 41, 59)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)


def add_header(slide, title: str, subtitle: str = "") -> None:
    """Style consistent slide header bar and title."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = LIGHT_BG

    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.7), Inches(0.35), Inches(11.9), Inches(1.05))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = NAVY

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(14)
        p2.font.color.rgb = SLATE


def add_bullets(slide, items: list[str], top: float = 1.55, left: float = 0.8, width: float = 11.7, font_size: int = 18) -> None:
    """Add formatted bullet list to slide."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5.3))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {item}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK
        p.space_after = Pt(12)


def set_notes(slide, text: str) -> None:
    """Attach speaker notes for voiceover recording."""
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def build_deck() -> None:
    """Create the 10-slide presentation file."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((DATA_DIR / "processed/dataset_summary.json").read_text(encoding="utf-8"))

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = NAVY
    tb = s1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Customer Review Sentiment Classification"
    p.font.size = Pt(42)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    p2.text = "Comparing Vanilla RNN and LSTM Trained From Scratch"
    p2.font.size = Pt(26)
    p2.font.color.rgb = RGBColor(147, 197, 253)
    p2.space_before = Pt(14)
    p3 = tf.add_paragraph()
    p3.text = "Deep Learning Semester Project | Self-Collected Dataset (4,998 Reviews) | Pure NumPy BPTT + Live Vercel Demo"
    p3.font.size = Pt(15)
    p3.font.color.rgb = RGBColor(203, 213, 225)
    p3.space_before = Pt(26)
    set_notes(
        s1,
        "Hello everyone! Today I'm presenting my Deep Learning semester project on Customer Review Sentiment Classification, comparing a basic Vanilla RNN and an LSTM trained strictly from scratch on a self-collected dataset.",
    )

    # Slide 2: Problem Statement
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Problem Statement & Motivation", "Why sequence order and long-term memory matter in customer reviews")
    add_bullets(
        s2,
        [
            "Goal: Binary sequence classification — predict Negative (0) vs. Positive (1) sentiment from raw review text.",
            "Real customer reviews are multi-sentence narratives with delayed negation and contrast (e.g., praising UI first, then reporting a broken refund).",
            "Bag-of-words averages lose order; Vanilla RNNs forget early context over long spans; LSTMs use gated memory to bridge long-range dependencies.",
            "Constraint: No pretrained embeddings or transformers — train both models from random initialization on identical splits.",
        ],
    )
    set_notes(
        s2,
        "Customer reviews are much longer and trickier than short tweets. A customer might compliment an app in sentence one, then describe a terrible refund experience in sentence four. Our goal is to test whether an LSTM's gated memory genuinely outperforms a basic Vanilla RNN when both are trained from scratch on the exact same data.",
    )

    # Slide 3: Dataset Collection
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Primary Dataset Collection", "5,000 real reviews gathered programmatically via google-play-scraper")
    add_bullets(
        s3,
        [
            "Collected 5,000 English customer reviews across 5 shopping apps: Amazon Shopping, eBay, Walmart, AliExpress, and Temu (1,000 each).",
            "Balanced star-rating sampling: 250 reviews per app for 1, 2, 4, and 5 stars (excluding ambiguous 3-star reviews).",
            "Stored anonymized SHA-256 review IDs, star ratings, app names, review text, and timestamps in data/raw/.",
            "Reproducible pipeline: scripts/collect_reviews.py and scripts/prepare_dataset.py included in GitHub repo.",
        ],
    )
    set_notes(
        s3,
        "Instead of downloading a pre-packaged benchmark, I collected 5,000 real customer reviews directly from the Google Play Store across Amazon, eBay, Walmart, AliExpress, and Temu, sampling evenly across 1, 2, 4, and 5-star ratings.",
    )

    # Slide 4: Preparation & Challenges
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Data Preparation, Splits & Challenges", "Strict leakage-free pipeline shared identically by both models")
    add_bullets(
        s4,
        [
            f"Cleaned, deduplicated, and balanced to {summary['balanced_total']:,} reviews (2,499 Negative / 2,499 Positive).",
            "Fixed stratified 70 / 15 / 15 splits (seed=42): 3,498 Train | 750 Validation | 750 Held-Out Test.",
            f"Train-only vocabulary: {summary['vocab_size']:,} tokens (min_freq=2, <PAD>=0, <UNK>=1), max sequence length = {summary['max_seq_len']}.",
            f"Key challenges: Long reviews (median {summary['token_length_stats']['median']} tokens, max {summary['token_length_stats']['max']}), slang/typos, and star-rating noise.",
        ],
    )
    set_notes(
        s4,
        "After cleaning and balancing to 4,998 reviews, I locked in a 70-15-15 stratified split and built a 4,747-word vocabulary strictly from the training split to prevent data leakage. A major challenge is length: median review length is 63 tokens, and some users leave contradictory star ratings after editing their text.",
    )

    # Slide 5: Vanilla RNN Architecture
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Basic Vanilla RNN From Scratch", f"Pure NumPy forward pass & BPTT ({metrics['rnn']['param_count']:,} parameters)")
    add_bullets(
        s5,
        [
            "48-dim trainable word embedding (initialized N(0, 0.08²)) + Dropout (0.30).",
            "Recurrence: h_t = tanh(x_t W_ih + h_{t-1} W_hh + b_h) with orthogonal W_hh (hidden_dim = 64).",
            "Padding masks preserve h_{t-1} on <PAD> steps so trailing padding never corrupts the final state.",
            "Manual Backpropagation Through Time (BPTT) verified via finite-difference gradient check (error 7.83e-9).",
        ],
    )
    set_notes(
        s5,
        "Both architectures were written from scratch in pure NumPy with manual Backpropagation Through Time, verified numerically. The Vanilla RNN uses a single tanh hidden state with orthogonal recurrent weights and padding masks, totaling about 235,000 parameters.",
    )

    # Slide 6: LSTM Architecture
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. LSTM Architecture From Scratch", f"Gated cell state & BPTT ({metrics['lstm']['param_count']:,} parameters)")
    add_bullets(
        s6,
        [
            "Identical 48-dim trainable embedding, 64 hidden units, dropout (0.30), and Adam optimizer (lr=0.0025).",
            "Four gates per time step: Input (i_t), Forget (f_t, bias=+1.0), Candidate (g_t), and Output (o_t).",
            "Additive cell state update: c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t, preventing exponential gradient decay.",
            "Manual BPTT gradient check passed with 3.34e-6 relative error; trained with gradient clipping (norm 1.0).",
        ],
    )
    set_notes(
        s6,
        "The LSTM keeps the exact same embedding size, hidden dimension, and optimizer, but adds four gates and an additive cell state with forget-gate bias initialized to +1.0 so early signals propagate cleanly across 60 to 80 tokens.",
    )

    # Slide 7: Training Curves & Challenges
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Training Dynamics & Challenges", "LSTM converges faster and smoother; both require early stopping")
    s7.shapes.add_picture(str(RESULTS_DIR / "training_curves.png"), Inches(0.55), Inches(1.45), width=Inches(12.2))
    tb7 = s7.shapes.add_textbox(Inches(0.75), Inches(5.35), Inches(11.8), Inches(1.6))
    tf7 = tb7.text_frame
    tf7.word_wrap = True
    p7 = tf7.paragraphs[0]
    p7.text = (
        f"• RNN peaked at Epoch {metrics['rnn']['best_epoch']} (val_loss={metrics['training_summary']['rnn']['best_val_loss']:.4f}, "
        f"val_F1={metrics['training_summary']['rnn']['best_val_f1']:.4f}) with high validation volatility.\n"
        f"• LSTM peaked at Epoch {metrics['lstm']['best_epoch']} (val_loss={metrics['training_summary']['lstm']['best_val_loss']:.4f}, "
        f"val_F1={metrics['training_summary']['lstm']['best_val_f1']:.4f}) and resisted overfitting longer."
    )
    p7.font.size = Pt(16)
    p7.font.color.rgb = DARK
    set_notes(
        s7,
        "Looking at the training curves, both models quickly fit the 3,498 training reviews, making early stopping essential. Notice how the orange Vanilla RNN validation curve spikes erratically, whereas the blue LSTM curve reaches a much lower validation loss of 0.41 at Epoch 4.",
    )

    # Slide 8: Held-Out Test Comparison
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Held-Out Test Set Results (N = 750)", "LSTM outperforms Vanilla RNN across accuracy, precision, F1, and ROC-AUC")
    rnn_m, lstm_m = metrics["rnn"], metrics["lstm"]
    add_bullets(
        s8,
        [
            f"Accuracy: LSTM {lstm_m['accuracy']*100:.2f}% vs. Vanilla RNN {rnn_m['accuracy']*100:.2f}% (+2.40%)",
            f"Precision: LSTM {lstm_m['precision']*100:.2f}% vs. Vanilla RNN {rnn_m['precision']*100:.2f}% (False Positives reduced 73 -> 55)",
            f"F1-Score: LSTM {lstm_m['f1']*100:.2f}% vs. Vanilla RNN {rnn_m['f1']*100:.2f}%  |  ROC-AUC: {lstm_m['roc_auc']:.4f} vs. {rnn_m['roc_auc']:.4f}",
            f"Length Breakdown: On 36+ token reviews (n=616), LSTM achieved {lstm_m['by_length']['long_36_plus']['accuracy']*100:.2f}% vs. RNN {rnn_m['by_length']['long_36_plus']['accuracy']*100:.2f}%.",
        ],
    )
    set_notes(
        s8,
        "On the held-out 750-review test set, LSTM wins decisively: 84.53% accuracy versus 82.13%, 84.41% F1 versus 82.41%, and a +0.05 jump in ROC-AUC from 0.8636 to 0.9136, cutting false positives from 73 down to 55.",
    )

    # Slide 9: Error Analysis
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Where Each Model Performed Well or Struggled", "Qualitative analysis on real test-set customer reviews")
    add_bullets(
        s9,
        [
            "Both Excel on Direct Reviews: Short/clear praise and complaints (>96% accuracy on 5–15 token reviews).",
            "LSTM Wins on Delayed Contrast: On a 101-token eBay review ('App is really good for buying but... BS from eBay'), RNN predicted 97.5% Positive while LSTM correctly predicted Negative (41.0%).",
            "LSTM Wins on Long Complaints: On 96–98 token Temu/Walmart complaints, RNN gave >91% Positive while LSTM gave 6.5% and 26.1%.",
            "Shared Struggles: Reviews >80 tokens whose verdict is truncated at the end, and rating noise (4★ review whose text says 'I'm giving it one star').",
        ],
    )
    set_notes(
        s9,
        "Inspecting real predictions explains the gap. When a review starts positively before pivoting to a complaint—like the eBay review saying 'App is really good for buying but prepare for BS'—Vanilla RNN gets misled by the opening and outputs 97.5% Positive, while LSTM catches the negative verdict. Both models only struggle when key context falls past our 80-token cutoff or when a user's star rating contradicts their text.",
    )

    # Slide 10: Live Demo & Conclusion
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Live Vercel Web Demo & Conclusion", "Real-time browser inference using exported RNN & LSTM weights")
    add_bullets(
        s10,
        [
            "Deployed an interactive Next.js web app on Vercel running real-time TypeScript inference with our exact exported weights.",
            "Includes side-by-side predictions, token-ID inspector, interactive epoch curves, dataset summary, report, and video links.",
            "Key Takeaway: Even with identical parameters, splits, and training budget, LSTM's gated cell memory yields cleaner calibration (+0.05 AUC) and stronger long-review generalization.",
            "Thank you! Links to GitHub, Vercel Demo, Report, and LinkedIn are included in the submission.",
        ],
    )
    set_notes(
        s10,
        "Finally, I exported the trained weight matrices into a Next.js web application deployed on Vercel so anyone can type a review and watch both our Vanilla RNN and LSTM run live side-by-side. Overall, this project clearly demonstrates why LSTM's gated cell state solves the vanishing-gradient limitations of Vanilla RNNs on real-world customer feedback. Thank you for watching!",
    )

    out_path = OUT_DIR / "Customer_Review_Sentiment_RNN_vs_LSTM.pptx"
    prs.save(out_path)
    print(f"Saved presentation to {out_path}")


if __name__ == "__main__":
    build_deck()
