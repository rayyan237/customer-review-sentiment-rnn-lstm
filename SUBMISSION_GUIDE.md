# Submission & Publishing Checklist (Due 15 Dec 2026, 11:59 PM PKT)

Everything is built, trained, evaluated, and ready in this local Git repository. Follow these steps in order:

---

## Step 1: Push to Public GitHub Repository
1. Create a new **public** repository on GitHub (e.g. `customer-review-sentiment-rnn-lstm`).
2. Add it as your `origin` remote and push:
   ```bash
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git branch -M main
   git push -u origin main
   ```

---

## Step 2: Record & Upload Narrated Presentation (YouTube)
1. Open `presentation/Customer_Review_Sentiment_RNN_vs_LSTM.pptx`.
2. Read/adapt `presentation/voiceover_script.md` while screen-recording the slides (and optionally showing the live web demo).
3. Upload the video to YouTube as **Public** or **Unlisted**.
4. Copy the YouTube video URL.

---

## Step 3: Deploy Frontend to Vercel
1. Go to [vercel.com/new](https://vercel.com/new) and import your GitHub repository.
2. **Important:** Set **Root Directory** to `web`.
3. Under **Environment Variables** in Vercel, add (optional but recommended so all links on the site are live):
   - `NEXT_PUBLIC_GITHUB_URL` = your GitHub repo URL
   - `NEXT_PUBLIC_YOUTUBE_URL` = your YouTube video URL
   - `NEXT_PUBLIC_LINKEDIN_URL` = (add after Step 4 and redeploy, or update `web/src/config/projectLinks.ts` and push)
4. Click **Deploy**. Verify:
   - `/` loads the live side-by-side RNN vs. LSTM demo and charts
   - `/report` displays the full project report
   - `/presentation` embeds your YouTube video & slide outline

---

## Step 4: Share LinkedIn Post
Use `results/training_curves.png` (or a screenshot of your Vercel live demo) as the post image.

### Ready-to-Use LinkedIn Post Copy
> Excited to share my Deep Learning semester project: **Customer Review Sentiment Classification — Vanilla RNN vs. LSTM From Scratch**!
>
> Instead of relying on pretrained transformers or pre-packaged benchmarks, I built the entire pipeline from the ground up:
> - **Self-Collected Dataset:** Gathered 5,000 real customer reviews across Amazon Shopping, eBay, Walmart, AliExpress, and Temu, cleaned and balanced to 4,998 reviews with fixed 70/15/15 splits.
> - **From-Scratch Implementation:** Coded both a Vanilla RNN and an LSTM with manual Backpropagation Through Time (BPTT) in pure NumPy and trained both on identical splits and vocabulary.
> - **Results (Held-Out Test Set, N=750):** LSTM outperformed Vanilla RNN across Accuracy (**84.53%** vs. **82.13%**), F1-Score (**84.41%** vs. **82.41%**), and ROC-AUC (**0.9136** vs. **0.8636**), especially on long multi-clause reviews where early praise turns into late complaints.
>
> Check out the interactive live demo (running the trained weights directly in the browser!), full code, report, and video walkthrough:
> - Live Demo (Vercel): https://customer-review-sentiment-rnn-lstm.vercel.app/
> - GitHub Repository: https://github.com/rayyan237/customer-review-sentiment-rnn-lstm
> - Video Walkthrough (YouTube): https://youtu.be/9YU15o7LULI
>
> Special thanks to @<TAG_YOUR_INSTRUCTOR> for guiding us through sequence modeling and Deep Learning fundamentals!
>
> #DeepLearning #MachineLearning #NLP #RNN #LSTM #DataScience #AI

---

## Step 5: LMS Submission Template
Paste the following into the LMS Online Text submission (after verifying every link opens in an Incognito browser window):

```text
Project Title: Customer Review Sentiment Classification (Vanilla RNN vs. LSTM From Scratch)

1. Public GitHub Repository: https://github.com/rayyan237/customer-review-sentiment-rnn-lstm
2. Live Vercel Web Demo: https://customer-review-sentiment-rnn-lstm.vercel.app/
3. Project Report: https://customer-review-sentiment-rnn-lstm.vercel.app/report  (also at https://github.com/rayyan237/customer-review-sentiment-rnn-lstm/blob/main/report/project_report.md)
4. Narrated Presentation Video (YouTube): https://youtu.be/9YU15o7LULI
5. LinkedIn Post: <YOUR_LINKEDIN_POST_URL>
```

### Final Verification Before Clicking Submit
- [ ] GitHub repository is **Public** and contains code, `data/`, `models/*.npz`, and `README.md`.
- [ ] Vercel URL opens cleanly in an Incognito window and live inference works.
- [ ] Report URL (`/report` or GitHub report) opens without login.
- [ ] YouTube video is **Public** or **Unlisted** (not Private).
- [ ] LinkedIn post is public and includes project image, description, project link, and instructor tag.
