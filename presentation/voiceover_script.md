# Narrated Presentation Voiceover Script (~4.5 Minutes)

Record this script while stepping through `presentation/Customer_Review_Sentiment_RNN_vs_LSTM.pptx` (or recording your screen + slides + live Vercel demo), then upload to YouTube as **Public** or **Unlisted**.

---

### Slide 1 — Title & Overview (~20s)
> "Hello everyone. Today I'm presenting my Deep Learning semester project on Customer Review Sentiment Classification, comparing a basic Vanilla RNN and an LSTM trained strictly from scratch on a self-collected dataset."

### Slide 2 — Problem Statement & Motivation (~25s)
> "Customer reviews on shopping platforms are much longer and trickier than short social media posts. A reviewer might start by praising a product or user interface, and then pivot mid-paragraph to a complaint about shipping, seller support, or a broken feature. Our goal is binary sentiment classification—predicting Negative or Positive sentiment—while comparing how a Vanilla RNN handles long-range dependencies versus a gated LSTM when both are trained from scratch on identical splits."

### Slide 3 — Primary Dataset Collection (~25s)
> "Rather than using a pre-packaged dataset, I collected 5,000 real English customer reviews directly from the Google Play Store using `google-play-scraper` across five major shopping apps: Amazon Shopping, eBay, Walmart, AliExpress, and Temu. For each app, I sampled 250 reviews across 1, 2, 4, and 5-star ratings and saved the anonymized review hashes, text, ratings, and collection metadata."

### Slide 4 — Data Preparation, Splits & Challenges (~30s)
> "After cleaning URLs, deduplicating, and balancing the classes, we obtained 4,998 reviews—2,499 Negative and 2,499 Positive. I locked in a fixed stratified 70/15/15 split—3,498 training, 750 validation, and 750 held-out test reviews—shared identically by both models. To avoid data leakage, the 4,747-token vocabulary was built strictly from the training split. Real-world challenges included long review lengths—median 63 tokens, max 292—informal slang, and occasional rating noise where users edited their complaint without updating their star score."

### Slide 5 — Basic Vanilla RNN From Scratch (~25s)
> "Both models were implemented from scratch in pure NumPy—writing both the forward pass and manual Backpropagation Through Time, verified numerically with finite-difference gradient checks. The Vanilla RNN uses a 48-dimensional trainable embedding, 64 hidden units with orthogonal recurrent initialization, dropout of 0.30, and padding masks so trailing PAD tokens preserve the final real hidden state."

### Slide 6 — LSTM From Scratch (~25s)
> "The LSTM uses the exact same embedding dimension, hidden size, dropout, and Adam optimizer, but replaces the single tanh recurrence with four gates—input, forget, candidate, and output—and an additive cell state. Initializing the forget-gate bias to +1.0 encourages gradients to flow cleanly across long sequences."

### Slide 7 — Training Dynamics & Challenges (~30s)
> "Looking at the training and validation curves across 18 epochs, both models quickly fit the 3,498 training reviews, reaching over 98% training accuracy. That made early stopping via validation F1 essential. Notice how the Vanilla RNN's validation curve oscillates noticeably, peaking at Epoch 6 with a validation loss of 0.59, whereas the LSTM converges smoothly, reaching its lowest validation loss of 0.41 at Epoch 4."

### Slide 8 — Held-Out Test Results (~30s)
> "On the 750 held-out test reviews, LSTM outperforms Vanilla RNN across every metric: 84.53% accuracy versus 82.13%, 84.41% F1 versus 82.41%, and a +0.05 improvement in ROC-AUC from 0.8636 to 0.9136, cutting false positives from 73 down to 55. On longer reviews of 36+ tokens, LSTM leads by 2.6 percentage points."

### Slide 9 — Qualitative Error Analysis (~35s)
> "Inspecting real test predictions shows why. On a 101-token eBay review that starts with 'App is really good for buying but if you are a seller prepare for some kind of BS...', the Vanilla RNN latched onto the opening praise and predicted 97.5% Positive, while the LSTM retained the later complaint and correctly predicted Negative. Both models performed near 100% on short direct reviews, and struggled mainly when decisive complaints appeared past the 80-token truncation cutoff or when a user's star rating contradicted their own review text."

### Slide 10 — Live Vercel Demo & Conclusion (~25s)
> "Finally, I exported the trained weight matrices into a Next.js web application deployed on Vercel, where you can type any review and watch both models run live inference side-by-side in the browser alongside the interactive charts, project report, and repository links. Thank you for watching!"
