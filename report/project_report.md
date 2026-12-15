# Project Report: Customer Review Sentiment Classification Using Vanilla RNN and LSTM From Scratch

## 1. Problem Statement

Online marketplaces and shopping applications receive thousands of customer reviews daily. Unlike short social-media posts, genuine customer reviews frequently span multiple sentences and combine mixed observations—starting with praise for pricing or UI before pivoting to complaints about shipping delays, seller disputes, or broken features.

We formulate **Customer Review Sentiment Analysis** as a binary sequence classification problem: given a variable-length review $x = (w_1, w_2, \dots, w_T)$, predict whether the underlying sentiment is **Negative ($y = 0$)** or **Positive ($y = 1$)**. To evaluate how architectural memory mechanisms affect real-world sequence modeling, we implement and train both a **basic Vanilla RNN** and a **Long Short-Term Memory (LSTM)** network strictly from scratch on identical data splits, without pretrained language models or pretrained embeddings.

---

## 2. Dataset Collection, Preparation & Challenges

### 2.1 Primary Data Collection
We built our own dataset (`scripts/collect_reviews.py`) from the Google Play Store using `google-play-scraper` across five major consumer shopping applications:
- **Amazon Shopping** (`com.amazon.mShop.android.shopping`) — 1,000 reviews
- **eBay** (`com.ebay.mobile`) — 1,000 reviews
- **Walmart** (`com.walmart.android`) — 1,000 reviews
- **AliExpress** (`com.alibaba.aliexpresshd`) — 1,000 reviews
- **Temu** (`com.einnovation.temu`) — 1,000 reviews

For each application, we sampled 250 English (`en`, `us`) reviews per star rating across `1, 2, 4, 5` stars (`MOST_RELEVANT` sort), yielding **5,000 raw customer reviews** with anonymized SHA-256 review hashes, app metadata, star ratings, review text, helpfulness counts, and timestamps (`data/raw/customer_reviews_raw.csv` and `data/raw/collection_metadata.json`).

### 2.2 Cleaning, Balancing & Fixed Splits
Using `scripts/prepare_dataset.py` (fixed seed `42`):
1. **Cleaning & Deduplication:** Removed URLs, collapsed whitespace, deduplicated by lowercased text (`5,000 -> 5,000`), and filtered out reviews with fewer than 5 tokens or `<90%` ASCII characters (`4,999` remaining).
2. **Label Mapping & Class Balancing:** Mapped `1–2` stars to `Negative (0)` and `4–5` stars to `Positive (1)`, then balanced classes to **2,499 Negative** and **2,499 Positive** (**4,998 total reviews**).
3. **Leakage-Free Fixed Splits:** Stratified `70% / 15% / 15%` split produced **3,498 train**, **750 validation**, and **750 held-out test** reviews (`data/splits/train.csv`, `val.csv`, `test.csv`). **Both models trained, validated, and tested on the exact same split files.**
4. **Train-Only Vocabulary:** Regex tokenization (`[a-z0-9']+|[!?]`) constructed a **4,747-token** vocabulary (`min_freq = 2`, `<PAD> = 0`, `<UNK> = 1`) strictly from `train.csv`, with sequences padded/truncated to `max_seq_len = 80`.

### 2.3 Dataset Challenges
- **Long Sequences:** Unlike short sentiment snippets, collected reviews have a **median length of 63 tokens**, mean **62.51**, 90th percentile **93**, and max **292 tokens**. Truncating at 80 tokens drops the final sentences of very long reviews.
- **Noisy Ratings & Mixed Text:** Some users edit review text without updating their star rating (e.g., a 4-star Walmart review whose text ends with *"I'm giving it one star"*), introducing natural label noise.
- **Informal Language:** Typos (`"there terms"`), abbreviations (`"bs"`), emojis, and domain-specific terms (`"scan n go"`, `"Prime"`, `"evri"`) increase out-of-vocabulary pressure.

---

## 3. Model Architectures (From Scratch)

Both models were implemented from scratch in pure NumPy (`src/models.py`) with explicit forward recurrence and manual Backpropagation Through Time (BPTT), verified via finite-difference numerical gradient checks (max relative error `7.83e-9` for RNN and `3.34e-6` for LSTM).

### 3.1 Basic Vanilla RNN (`235,153` parameters)
- **Embedding Layer:** Trainable `4,747 x 48` matrix initialized from $\mathcal{N}(0, 0.08^2)$ (padding row fixed to zero).
- **Recurrence:** At each non-padding step $t$:
  $$h_t = \tanh(x_t W_{ih} + h_{t-1} W_{hh} + b_h)$$
  with Xavier-uniform $W_{ih}$ and orthogonal $W_{hh} \in \mathbb{R}^{64 \times 64}$. Padding tokens preserve $h_{t-1}$ via a binary mask.
- **Classification Head:** Dropout (`0.30`) on embeddings and final hidden state $h_T$, followed by linear projection $W_{fc} \in \mathbb{R}^{64 \times 1}$ and sigmoid probability.

### 3.2 LSTM (`256,849` parameters)
- **Embedding Layer:** Identical `4,747 x 48` randomly initialized embedding layer.
- **Gated Recurrence:** At each non-padding step $t$:
  - Input, forget, candidate, and output gates computed jointly via $x_t W_{ih} + h_{t-1} W_{hh} + b_{\text{gates}}$, with the **forget-gate bias initialized to $+1.0$** to encourage early long-range gradient flow.
  - Cell state $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ and hidden state $h_t = o_t \odot \tanh(c_t)$, masked on `<PAD>` tokens.
- **Classification Head:** Identical dropout (`0.30`) + linear head.

---

## 4. Training Setup & Challenges

Both models shared identical hyperparameters (`src/train.py`): Adam optimizer (`lr = 0.0025`, `weight_decay = 1e-4`), global gradient norm clipping (`1.0`), batch size `64`, Binary Cross-Entropy loss, and `18` epochs. Best checkpoints were selected by highest validation F1.

- **Training Time:** Vanilla RNN trained in **54.04 s**; LSTM trained in **186.85 s** (~3.46x slower per epoch due to 4 gate projections).
- **Training Challenges:**
  1. **Rapid Memorization / Overfitting:** With 3,498 training samples and ~235k–257k parameters (mostly in embeddings), both models reached `>98%` training accuracy by Epoch 14 while validation loss rose after Epoch 4–6. Best-validation-F1 checkpointing (RNN Epoch 6, LSTM Epoch 4) was essential.
  2. **Vanilla RNN Validation Instability:** Vanilla RNN validation accuracy swung noticeably between epochs (e.g., `76.93%` -> `70.27%` -> `80.80%` -> `75.07%`), whereas LSTM stabilized above `80%` from Epoch 1 onward and achieved a much lower minimum validation loss (`0.4098` vs. `0.5905`).

![Training Curves and Held-Out Test Comparison](../results/training_curves.png)

---

## 5. Held-Out Test Results & Analysis

Evaluated once on the held-out test set (`N = 750`, balanced 375 Negative / 375 Positive):

| Metric | Vanilla RNN | LSTM | Delta (LSTM - RNN) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 82.13% | **84.53%** | +2.40% |
| **Precision** | 81.14% | **85.09%** | +3.95% |
| **Recall** | 83.73% | 83.73% | 0.00% |
| **F1-Score** | 82.41% | **84.41%** | +2.00% |
| **ROC-AUC** | 0.8636 | **0.9136** | +0.0500 |
| **Confusion Matrix (TN, FP / FN, TP)** | `[302, 73 / 61, 314]` | `[320, 55 / 61, 314]` | -18 False Positives |

### Accuracy by Review Length Bucket
| Length Bucket | Test Samples | Vanilla RNN Acc | LSTM Acc |
| :--- | :---: | :---: | :---: |
| Short (`5–15` tokens) | 26 | 96.15% | **100.00%** |
| Medium (`16–35` tokens) | 108 | 84.26% | **85.19%** |
| Long (`36+` tokens) | 616 | 81.17% | **83.77%** |

---

## 6. Example Predictions & Discussion

1. **Where Both Performed Well (Clear Sentiment):**
   - *eBay (4★, 52 tokens):* *"Ebay app is a very easy app to navigate through! I can always find the items I am looking for at a good price..."* → RNN `98.32%` Pos, LSTM `99.07%` Pos (Both Correct).
   - *Amazon Shopping (1★, 91 tokens):* *"Canceled Prime a while back... tracking has become useless... no one shows up."* → RNN `0.57%` Pos, LSTM `3.67%` Pos (Both Correct).
2. **Where LSTM Succeeded and Vanilla RNN Struggled (Delayed Contrast & Long Reviews):**
   - *eBay (2★, 101 tokens):* *"App is really good for buying but if you are a seller prepare for some kind of BS from eBay..."* → **RNN predicted Positive (`97.49%`)**, fooled by early praise; **LSTM predicted Negative (`41.01%`)**, retaining the negative complaint through the cell state.
   - *Temu (1★, 96 tokens):* *"!!!Warning!!! Temu has changed very little. They take the word of a third party seller..."* → **RNN predicted Positive (`91.57%`)**; **LSTM confidently predicted Negative (`6.48%`)**.
   - *Walmart (1★, 98 tokens):* *"we NEED a DEDICATED and EASY TO LOCATE scan n go button... 1 star in the meantime."* → **RNN predicted Positive (`96.43%`)**; **LSTM predicted Negative (`26.10%`)**.
3. **Where Both Struggled (Truncation & Label Noise):**
   - *AliExpress (2★, 114 tokens):* A long dispute review ending with *"It used to be good until now 😞"* after token 80—truncation cut off the final sentiment shift, so both predicted Positive.
   - *Walmart (4★, 108 tokens):* Rated 4 stars in the store metadata, yet the text explicitly states *"I'm giving it one star."* Both models predicted Negative (`3.88%` and `13.53%`), reflecting noisy user star ratings rather than model failure.

---

## 7. Conclusion

On a self-collected 4,998-review customer sentiment dataset, **LSTM consistently outperformed Vanilla RNN** across accuracy (`84.53%` vs. `82.13%`), F1-score (`84.41%` vs. `82.41%`), precision (`85.09%` vs. `81.14%`), and especially ROC-AUC (`0.9136` vs. `0.8636`), while converging faster and cutting false positives by 24.7%. The additive cell state and forget-gate gating proved decisive on multi-clause reviews where positive framing precedes negative complaints.
