# Customer Review Sentiment Classification: Vanilla RNN vs. LSTM From Scratch

A Deep Learning semester project comparing a **basic Vanilla RNN** and an **LSTM** implemented and trained strictly **from scratch** (pure NumPy forward pass + manual Backpropagation Through Time) on a **self-collected customer review dataset** of 4,998 Google Play Store shopping reviews.

---

## Quick Links
- **Public GitHub Repository:** https://github.com/rayyan237/customer-review-sentiment-rnn-lstm
- **Live Vercel Web Demo:** *(Add your Vercel deployment URL after deploying `web/`)*
- **Project Report:** [`report/project_report.md`](report/project_report.md) (also rendered at `/report` in the web app)
- **Presentation Slides & Script:** [`presentation/Customer_Review_Sentiment_RNN_vs_LSTM.pptx`](presentation/Customer_Review_Sentiment_RNN_vs_LSTM.pptx) | [`presentation/voiceover_script.md`](presentation/voiceover_script.md)
- **YouTube Presentation Video:** *(Add your YouTube URL after uploading)*
- **LinkedIn Post:** *(Add your LinkedIn URL after posting)*

---

## Results Summary (Held-Out Test Set, `N = 750`)

Both models share identical fixed splits (`3,498` train / `750` val / `750` test), identical train-only vocabulary (`4,747` tokens, `max_seq_len = 80`), `embed_dim = 48`, `hidden_dim = 64`, `dropout = 0.30`, and Adam (`lr = 0.0025`, `weight_decay = 1e-4`, `grad_clip = 1.0`).

| Model | Params | Best Epoch | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla RNN** | 235,153 | 6 | 82.13% | 81.14% | 83.73% | 82.41% | 0.8636 |
| **LSTM** | 256,849 | 4 | **84.53%** | **85.09%** | 83.73% | **84.41%** | **0.9136** |

![Training Curves & Held-Out Test Comparison](results/training_curves.png)

### Key Findings
- **Short Reviews (`5–15` tokens, `n=26`):** Vanilla RNN `96.15%`, LSTM `100.00%`
- **Long Reviews (`36+` tokens, `n=616`):** Vanilla RNN `81.17%`, LSTM `83.77%`
- **Delayed Contrast:** On long multi-clause reviews that begin positively and pivot to complaints (e.g., *"App is really good for buying but if you are a seller prepare for some kind of BS..."*), Vanilla RNN frequently fails while LSTM preserves the late complaint via its gated cell state.

---

## Repository Structure

```text
├── data/
│   ├── raw/                  # Raw collected reviews & collection_metadata.json
│   ├── processed/            # Cleaned balanced dataset & dataset_summary.json
│   └── splits/               # Fixed train.csv / val.csv / test.csv
├── scripts/
│   ├── collect_reviews.py    # Google Play Store review collector
│   ├── prepare_dataset.py    # Cleaning, balancing, fixed splits, train-only vocab
│   └── export_for_web.py     # Export trained weights & metrics to web/
├── src/
│   ├── dataset.py            # Deterministic tokenizer & NumPy batch loader
│   ├── models.py             # VanillaRNNClassifier, LSTMClassifier (manual BPTT), Adam
│   ├── metrics.py            # Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
│   ├── train.py              # Shared training & validation loop
│   └── evaluate.py           # Held-out test evaluation, curves & curated examples
├── models/
│   ├── rnn_best.npz          # Saved Vanilla RNN weights
│   ├── lstm_best.npz         # Saved LSTM weights
│   ├── rnn_meta.json         # RNN checkpoint metadata
│   ├── lstm_meta.json        # LSTM checkpoint metadata
│   └── vocab.json            # Train-only vocabulary (4,747 tokens)
├── results/
│   ├── metrics.json          # Full held-out test metrics
│   ├── training_history.json # Epoch-by-epoch train/val logs
│   ├── training_curves.png   # Loss, accuracy & test comparison plot
│   └── example_predictions.json
├── report/
│   └── project_report.md     # Complete written project report
├── presentation/
│   ├── build_presentation.py # Script to generate PPTX deck
│   ├── Customer_Review_Sentiment_RNN_vs_LSTM.pptx
│   └── voiceover_script.md   # Narrated presentation script
└── web/                      # Next.js + Tailwind live demo for Vercel
```

---

## Reproduction Instructions

### 1. Install Python Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Collect & Prepare Dataset *(Optional — raw & split CSVs are already committed)*
```bash
python scripts/collect_reviews.py
python scripts/prepare_dataset.py
```

### 3. Train Both Models From Scratch & Evaluate
```bash
python -m src.train
python -m src.evaluate
python scripts/export_for_web.py
```

### 4. Run or Deploy the Next.js Web Demo
```bash
cd web
npm install
npm run dev
```
For **Vercel Deployment**:
1. Import your GitHub repository in Vercel.
2. Set **Root Directory** to `web`.
3. Optionally set environment variables in Vercel Project Settings (`NEXT_PUBLIC_GITHUB_URL`, `NEXT_PUBLIC_YOUTUBE_URL`, `NEXT_PUBLIC_LINKEDIN_URL`) or edit `web/src/config/projectLinks.ts` before pushing.
4. Click **Deploy**.
