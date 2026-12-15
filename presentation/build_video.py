"""Render 1080p narrated presentation MP4 from slides + Edge neural TTS voiceover."""

from __future__ import annotations

import asyncio
import json
import subprocess
import textwrap
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("presentation")
BUILD_DIR = OUT_DIR / "_build"
RESULTS_DIR = Path("results")
DATA_DIR = Path("data")
FINAL_MP4 = OUT_DIR / "Customer_Review_Sentiment_Presentation.mp4"

VOICE = "en-US-AndrewNeural"
W, H = 1920, 1080

NAVY = (15, 23, 42)
BLUE = (37, 99, 235)
BLUE_LIGHT = (219, 234, 254)
AMBER = (217, 119, 6)
SLATE = (71, 85, 105)
DARK = (30, 41, 59)
BG = (248, 250, 252)
WHITE = (255, 255, 255)
BORDER = (226, 232, 240)


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    """Load crisp Windows system fonts with graceful fallback."""
    candidates = []
    if mono:
        candidates = ["C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"]
    elif bold:
        candidates = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
    else:
        candidates = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]

    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    max_width_chars: int,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    line_spacing: int = 12,
) -> int:
    """Draw wrapped text and return ending y coordinate."""
    lines = textwrap.wrap(text, width=max_width_chars)
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        bbox = draw.textbbox((x, y), line, font=font)
        y += (bbox[3] - bbox[1]) + line_spacing
    return y


def new_slide(title: str, subtitle: str, slide_num: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Create a styled 1920x1080 content slide."""
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (W, 16)], fill=BLUE)

    f_title = load_font(52, bold=True)
    f_sub = load_font(26)
    f_foot = load_font(20)

    draw.text((90, 62), title, font=f_title, fill=NAVY)
    draw.text((90, 134), subtitle, font=f_sub, fill=SLATE)
    draw.line([(90, 186), (W - 90, 186)], fill=BORDER, width=3)

    draw.text(
        (90, H - 58),
        "Customer Review Sentiment Classification  |  Vanilla RNN vs. LSTM From Scratch",
        font=f_foot,
        fill=SLATE,
    )
    draw.text((W - 180, H - 58), f"Slide {slide_num} / 10", font=f_foot, fill=SLATE)
    return img, draw


def draw_bullet_cards(draw: ImageDraw.ImageDraw, bullets: list[tuple[str, str]], start_y: int = 230) -> None:
    """Render clean card rows with bold headings and explanations."""
    f_head = load_font(30, bold=True)
    f_body = load_font(26)
    y = start_y
    for heading, body in bullets:
        card_h = 152
        draw.rounded_rectangle([(90, y), (W - 90, y + card_h)], radius=18, fill=WHITE, outline=BORDER, width=2)
        draw.rounded_rectangle([(90, y), (104, y + card_h)], radius=6, fill=BLUE)
        draw.text((134, y + 22), heading, font=f_head, fill=NAVY)
        draw_wrapped(draw, body, 134, y + 72, max_width_chars=96, font=f_body, fill=DARK, line_spacing=8)
        y += card_h + 26


def build_slides_and_scripts() -> list[tuple[Path, str]]:
    """Render all 10 slide PNGs and return (image_path, voiceover_text) pairs."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((DATA_DIR / "processed/dataset_summary.json").read_text(encoding="utf-8"))
    rnn_m, lstm_m = metrics["rnn"], metrics["lstm"]

    slides_data: list[tuple[Image.Image, str]] = []

    # Slide 1: Cover
    s1 = Image.new("RGB", (W, H), NAVY)
    d1 = ImageDraw.Draw(s1)
    d1.rectangle([(0, 0), (W, 18)], fill=BLUE)
    d1.rounded_rectangle([(110, 190), (610, 246)], radius=24, fill=(30, 58, 138))
    d1.text((140, 202), "DEEP LEARNING SEMESTER PROJECT", font=load_font(24, bold=True), fill=BLUE_LIGHT)
    d1.text((110, 290), "Customer Review Sentiment\nClassification", font=load_font(78, bold=True), fill=WHITE)
    d1.text((110, 505), "Vanilla RNN vs. LSTM Trained From Scratch", font=load_font(44, bold=True), fill=(147, 197, 253))
    d1.line([(110, 600), (1000, 600)], fill=(51, 65, 85), width=3)
    d1.text(
        (110, 640),
        "Self-Collected Dataset (4,998 Google Play Reviews)  |  Pure NumPy BPTT  |  Live Vercel Demo",
        font=load_font(28),
        fill=(203, 213, 225),
    )
    slides_data.append(
        (
            s1,
            "Hello everyone. Today I am presenting my Deep Learning semester project on Customer Review Sentiment Classification, comparing a basic Vanilla RNN and an LSTM trained strictly from scratch on a self-collected dataset.",
        )
    )

    # Slide 2: Problem Statement
    s2, d2 = new_slide(
        "1. Problem Statement & Motivation",
        "Why sequence order and long-term memory matter in real customer reviews",
        2,
    )
    draw_bullet_cards(
        d2,
        [
            ("Binary Sequence Classification", "Predict whether a customer review expresses Negative (0) or Positive (1) sentiment directly from raw word sequences."),
            ("Delayed Contrast & Negation", "Real reviews often start with praise before pivoting mid-paragraph to complaints about shipping, disputes, or refunds."),
            ("Why Compare RNN vs. LSTM?", "Vanilla RNNs suffer from vanishing gradients across long spans; LSTMs use gated cell states to retain long-range context."),
            ("Strict From-Scratch Constraint", "No pretrained transformers or word embeddings. Both models train from random initialization on identical data splits."),
        ],
    )
    slides_data.append(
        (
            s2,
            "Customer reviews on shopping platforms are much longer and trickier than short social media posts. A reviewer might start by praising a product or user interface, and then pivot mid-paragraph to a complaint about shipping, seller support, or a broken feature. Our goal is binary sentiment classification while comparing how a Vanilla RNN handles long-range dependencies versus a gated LSTM when both are trained from scratch on identical splits.",
        )
    )

    # Slide 3: Dataset Collection
    s3, d3 = new_slide(
        "2. Primary Dataset Collection",
        "5,000 real customer reviews collected via google-play-scraper",
        3,
    )
    draw_bullet_cards(
        d3,
        [
            ("Five Major Shopping Apps", "Collected 1,000 English reviews each from Amazon Shopping, eBay, Walmart, AliExpress, and Temu (5,000 raw reviews)."),
            ("Balanced Rating Sampling", "Sampled 250 reviews per star rating across 1, 2, 4, and 5 stars (excluding ambiguous 3-star reviews)."),
            ("Privacy & Provenance", "Stored anonymized SHA-256 review hashes, app names, star ratings, review text, and timestamps in data/raw/."),
            ("Reproducible Pipeline", "Full collection script (scripts/collect_reviews.py) and collection metadata JSON committed to GitHub."),
        ],
    )
    slides_data.append(
        (
            s3,
            "Rather than using a pre-packaged dataset, I collected 5,000 real English customer reviews directly from the Google Play Store using google-play-scraper across five major shopping apps: Amazon Shopping, eBay, Walmart, AliExpress, and Temu. For each app, I sampled 250 reviews across 1, 2, 4, and 5 star ratings and saved the anonymized hashes, text, ratings, and collection metadata.",
        )
    )

    # Slide 4: Preparation & Challenges
    s4, d4 = new_slide(
        "3. Data Preparation, Splits & Challenges",
        "Leakage-free preprocessing shared identically across both models",
        4,
    )
    draw_bullet_cards(
        d4,
        [
            ("Cleaning & Balancing", f"Deduplicated and filtered to {summary['balanced_total']:,} balanced reviews: 2,499 Negative (1-2 stars) and 2,499 Positive (4-5 stars)."),
            ("Fixed Stratified Splits (Seed 42)", "70% Train (3,498)  |  15% Validation (750)  |  15% Held-Out Test (750), saved to disk and shared identically."),
            ("Train-Only Vocabulary", f"Built a {summary['vocab_size']:,}-token vocabulary strictly from train.csv (min_freq=2, <PAD>=0, <UNK>=1), max length = {summary['max_seq_len']}."),
            ("Real-World Data Challenges", f"Long sequences (median {summary['token_length_stats']['median']} tokens, max {summary['token_length_stats']['max']}), typos, slang, and occasional contradictory star ratings."),
        ],
    )
    slides_data.append(
        (
            s4,
            "After cleaning URLs, deduplicating, and balancing the classes, we obtained 4,998 reviews, split evenly into 2,499 Negative and 2,499 Positive. I locked in a fixed stratified 70, 15, 15 split: 3,498 training, 750 validation, and 750 held-out test reviews, shared identically by both models. To avoid data leakage, the 4,747-token vocabulary was built strictly from the training split. Real-world challenges included long review lengths with a median of 63 tokens, informal slang, and occasional rating noise.",
        )
    )

    # Slide 5: Vanilla RNN
    s5, d5 = new_slide(
        "4. Basic Vanilla RNN From Scratch",
        f"Explicit NumPy forward recurrence + manual BPTT ({rnn_m['param_count']:,} parameters)",
        5,
    )
    draw_bullet_cards(
        d5,
        [
            ("Trainable Embedding Layer", "4,747 x 48 embedding matrix initialized randomly from N(0, 0.08^2) with dropout (0.30) and zero-fixed <PAD> vector."),
            ("Elman Tanh Recurrence", "At each step t: h_t = tanh(x_t W_ih + h_{t-1} W_hh + b_h), using 64 hidden units and orthogonal W_hh initialization."),
            ("Padding-Safe Masking", "Binary sequence masks preserve h_{t-1} across <PAD> steps so trailing padding never corrupts the final representation."),
            ("Verified Manual BPTT", "Backpropagation Through Time written explicitly in NumPy; finite-difference gradient check error = 7.83e-9."),
        ],
    )
    slides_data.append(
        (
            s5,
            "Both models were implemented from scratch in pure NumPy, writing both the forward pass and manual Backpropagation Through Time, verified numerically with finite-difference gradient checks. The Vanilla RNN uses a 48-dimensional trainable embedding, 64 hidden units with orthogonal recurrent initialization, dropout of 0.30, and padding masks so trailing pad tokens preserve the final real hidden state.",
        )
    )

    # Slide 6: LSTM
    s6, d6 = new_slide(
        "5. LSTM Architecture From Scratch",
        f"Gated cell state + manual BPTT ({lstm_m['param_count']:,} parameters)",
        6,
    )
    draw_bullet_cards(
        d6,
        [
            ("Controlled Fair Comparison", "Shares the exact same 48-dim embedding, 64 hidden units, dropout (0.30), Adam optimizer (lr=0.0025), and gradient clipping (1.0)."),
            ("Four Learned Gates", "Jointly computes Input (i_t), Forget (f_t), Candidate (g_t), and Output (o_t) gates at every token position."),
            ("Additive Cell State Memory", "Updates c_t = f_t * c_{t-1} + i_t * g_t with forget-gate bias initialized to +1.0 to preserve long-range gradient flow."),
            ("Verified Manual BPTT", "Full gated BPTT implemented explicitly in NumPy; finite-difference gradient check relative error = 3.34e-6."),
        ],
    )
    slides_data.append(
        (
            s6,
            "The LSTM uses the exact same embedding dimension, hidden size, dropout, and Adam optimizer, but replaces the single tanh recurrence with four gates—input, forget, candidate, and output—and an additive cell state. Initializing the forget-gate bias to plus one encourages gradients to flow cleanly across long sequences.",
        )
    )

    # Slide 7: Training Curves
    s7, d7 = new_slide(
        "6. Training Dynamics & Challenges",
        "LSTM converges faster and smoother; early stopping prevents overfitting",
        7,
    )
    curve_img = Image.open(RESULTS_DIR / "training_curves.png").convert("RGB")
    curve_img = curve_img.resize((1740, 522), Image.Resampling.LANCZOS)
    s7.paste(curve_img, (90, 215))
    d7.rounded_rectangle([(90, 775), (W - 90, 965)], radius=18, fill=WHITE, outline=BORDER, width=2)
    draw_wrapped(
        d7,
        f"• RNN peaked at Epoch {rnn_m['best_epoch']} (val_loss = {metrics['training_summary']['rnn']['best_val_loss']:.4f}, val_F1 = {metrics['training_summary']['rnn']['best_val_f1']:.4f}) with visible validation swings.\n"
        f"• LSTM peaked at Epoch {lstm_m['best_epoch']} (val_loss = {metrics['training_summary']['lstm']['best_val_loss']:.4f}, val_F1 = {metrics['training_summary']['lstm']['best_val_f1']:.4f}) and converged in fewer epochs.",
        130,
        800,
        max_width_chars=105,
        font=load_font(26),
        fill=DARK,
        line_spacing=12,
    )
    slides_data.append(
        (
            s7,
            "Looking at the training and validation curves across 18 epochs, both models quickly fit the 3,498 training reviews, reaching over 98 percent training accuracy. That made early stopping via validation F1 essential. Notice how the Vanilla RNN validation curve oscillates noticeably, peaking at Epoch 6 with a validation loss of 0.59, whereas the LSTM converges smoothly, reaching its lowest validation loss of 0.41 at Epoch 4.",
        )
    )

    # Slide 8: Test Comparison
    s8, d8 = new_slide(
        "7. Held-Out Test Set Results (N = 750)",
        "Evaluated once on the identical held-out test split",
        8,
    )
    draw_bullet_cards(
        d8,
        [
            ("Accuracy & F1-Score", f"LSTM achieves {lstm_m['accuracy']*100:.2f}% accuracy and {lstm_m['f1']*100:.2f}% F1, outperforming Vanilla RNN ({rnn_m['accuracy']*100:.2f}% acc, {rnn_m['f1']*100:.2f}% F1)."),
            ("Precision & Error Reduction", f"LSTM boosts Precision from {rnn_m['precision']*100:.2f}% to {lstm_m['precision']*100:.2f}%, cutting False Positives from 73 down to 55."),
            ("Probability Calibration (ROC-AUC)", f"LSTM reaches {lstm_m['roc_auc']:.4f} ROC-AUC vs. {rnn_m['roc_auc']:.4f} for Vanilla RNN (+0.0500 improvement)."),
            ("Performance on Long Reviews (36+ tokens, n=616)", f"LSTM maintains {lstm_m['by_length']['long_36_plus']['accuracy']*100:.2f}% accuracy vs. Vanilla RNN {rnn_m['by_length']['long_36_plus']['accuracy']*100:.2f}% (+2.60%)."),
        ],
    )
    slides_data.append(
        (
            s8,
            "On the 750 held-out test reviews, LSTM outperforms Vanilla RNN across every metric: 84.53 percent accuracy versus 82.13 percent, 84.41 percent F1 versus 82.41 percent, and a 0.05 improvement in ROC-AUC from 0.8636 to 0.9136, cutting false positives from 73 down to 55. On longer reviews of 36 or more tokens, LSTM leads by 2.6 percentage points.",
        )
    )

    # Slide 9: Error Analysis
    s9, d9 = new_slide(
        "8. Where Each Model Performed Well or Struggled",
        "Qualitative error analysis on held-out customer reviews",
        9,
    )
    draw_bullet_cards(
        d9,
        [
            ("Short & Clear Reviews (5-15 tokens)", "Both models excelled (LSTM 100.0%, RNN 96.15%) when positive or negative keywords appeared cleanly."),
            ("Delayed Contrast (LSTM Wins)", "On a 101-token eBay review ('App is really good for buying but... BS from eBay'), RNN predicted 97.5% Positive; LSTM correctly predicted Negative (41.0%)."),
            ("Long Multi-Sentence Complaints", "On 96-98 token Temu & Walmart complaints, Vanilla RNN predicted >91% Positive while LSTM correctly output Negative (6.5% and 26.1%)."),
            ("Shared Struggles (Truncation & Rating Noise)", "Reviews >80 tokens whose verdict is cut off, plus noisy ratings (a 4-star review whose text explicitly says 'I am giving it one star')."),
        ],
    )
    slides_data.append(
        (
            s9,
            "Inspecting real test predictions shows why. On a 101-token eBay review that starts with 'App is really good for buying, but if you are a seller prepare for some kind of BS', the Vanilla RNN latched onto the opening praise and predicted 97.5 percent Positive, while the LSTM retained the later complaint and correctly predicted Negative. Both models performed near 100 percent on short direct reviews, and struggled mainly when decisive complaints appeared past the 80-token truncation cutoff or when a user's star rating contradicted their own review text.",
        )
    )

    # Slide 10: Live Demo & Conclusion
    s10, d10 = new_slide(
        "9. Live Vercel Web Demo & Conclusion",
        "Real-time browser inference using exported weights + full reproduction repo",
        10,
    )
    draw_bullet_cards(
        d10,
        [
            ("Interactive Vercel Web Application", "Runs both trained RNN and LSTM models live in TypeScript on any user-typed review using the exact exported weight matrices."),
            ("Complete Project Hub", "Includes interactive training curves, confusion matrices, qualitative error showcase, embedded report (/report), and presentation (/presentation)."),
            ("Core Deep Learning Takeaway", "Under identical data, parameters, and training budget, LSTM's gated memory delivers better calibration and long-review generalization."),
            ("Thank You!", "Source code, dataset, saved weights, report, and links are included in the public GitHub repository and LMS submission."),
        ],
    )
    slides_data.append(
        (
            s10,
            "Finally, I exported the trained weight matrices into a Next.js web application deployed on Vercel, where you can type any review and watch both models run live inference side-by-side in the browser alongside the interactive charts, project report, and repository links. Thank you for watching!",
        )
    )

    items: list[tuple[Path, str]] = []
    for idx, (img, script) in enumerate(slides_data, start=1):
        img_path = BUILD_DIR / f"slide_{idx:02d}.png"
        img.save(img_path)
        items.append((img_path, script))
    return items


async def generate_audio(slides: list[tuple[Path, str]]) -> list[Path]:
    """Synthesize neural MP3 voiceover for each slide."""
    audio_paths: list[Path] = []
    for idx, (_, text) in enumerate(slides, start=1):
        mp3_path = BUILD_DIR / f"slide_{idx:02d}.mp3"
        communicate = edge_tts.Communicate(text, VOICE, rate="+3%")
        await communicate.save(str(mp3_path))
        audio_paths.append(mp3_path)
        print(f"Generated voiceover audio {mp3_path.name}")
    return audio_paths


def render_mp4(slides: list[tuple[Path, str]], audio_paths: list[Path]) -> None:
    """Assemble slide PNGs + voiceover MP3s into a YouTube-ready 1080p MP4."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    segment_paths: list[Path] = []

    for idx, ((img_path, _), mp3_path) in enumerate(zip(slides, audio_paths), start=1):
        seg_path = BUILD_DIR / f"segment_{idx:02d}.mp4"
        cmd = [
            ffmpeg,
            "-y",
            "-loop",
            "1",
            "-i",
            str(img_path),
            "-i",
            str(mp3_path),
            "-c:v",
            "libx264",
            "-tune",
            "stillimage",
            "-r",
            "30",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=1920:1080",
            "-shortest",
            str(seg_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        segment_paths.append(seg_path)
        print(f"Rendered video segment {seg_path.name}")

    concat_list = BUILD_DIR / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.name}'" for p in segment_paths),
        encoding="utf-8",
    )

    concat_cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(FINAL_MP4),
    ]
    subprocess.run(concat_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    size_mb = round(FINAL_MP4.stat().st_size / (1024 * 1024), 2)
    print(f"Created final YouTube video: {FINAL_MP4} ({size_mb} MB)")


def main() -> None:
    slides = build_slides_and_scripts()
    audio_paths = asyncio.run(generate_audio(slides))
    render_mp4(slides, audio_paths)


if __name__ == "__main__":
    main()
