import Link from "next/link";
import { ArrowLeft, Printer } from "lucide-react";
import dashboardData from "@/data/dashboard_data.json";

export default function ReportPage() {
  const { dataset_summary, metrics, example_predictions } = dashboardData;
  const rnn = metrics.rnn;
  const lstm = metrics.lstm;

  return (
    <article className="mx-auto max-w-4xl space-y-8 rounded-2xl border border-slate-200 bg-white p-8 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-5">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-blue-600 hover:underline"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to Interactive Demo
        </Link>
        <span className="inline-flex items-center gap-1.5 rounded-lg bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
          <Printer className="h-3.5 w-3.5" />
          Use Ctrl+P / Save as PDF for offline submission
        </span>
      </div>

      <header>
        <p className="text-xs font-bold uppercase tracking-wider text-blue-600">
          Deep Learning Semester Project Report
        </p>
        <h1 className="mt-2 text-3xl font-extrabold text-slate-900">
          Customer Review Sentiment Classification Using Vanilla RNN and LSTM From Scratch
        </h1>
        <p className="mt-2 text-sm text-slate-500">
          Task: Sequence Classification · Dataset: Self-Collected Google Play Shopping Reviews (N = {dataset_summary.balanced_total.toLocaleString()}) · Implementation: Pure NumPy Forward + BPTT
        </p>
      </header>

      <section className="space-y-2">
        <h2 className="text-xl font-bold text-slate-900">1. Problem Statement</h2>
        <p className="text-sm leading-relaxed text-slate-700">
          Customer reviews on e-commerce platforms are variable-length sequences that frequently combine initial praise with late complaints, negation, and multi-sentence context. We formulate sentiment analysis as binary sequence classification—predicting whether a customer review expresses <strong>Negative (0)</strong> or <strong>Positive (1)</strong> sentiment—and compare a basic Vanilla RNN against a Long Short-Term Memory (LSTM) network trained strictly from scratch on identical splits.
        </p>
      </section>

      <section className="space-y-3">
        <h2 className="text-xl font-bold text-slate-900">2. Dataset Collection, Preparation & Challenges</h2>
        <p className="text-sm leading-relaxed text-slate-700">
          Using a reproducible Python script (<code className="rounded bg-slate-100 px-1">scripts/collect_reviews.py</code>) powered by <code className="rounded bg-slate-100 px-1">google-play-scraper</code>, we collected <strong>5,000</strong> raw English customer reviews evenly across five shopping apps (Amazon Shopping, eBay, Walmart, AliExpress, and Temu; 250 reviews each for 1, 2, 4, and 5 stars). Ratings 1–2 were labeled Negative (0) and 4–5 were labeled Positive (1).
        </p>
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-700">
          <li><strong>Cleaning & Deduplication:</strong> Removed URLs, collapsed whitespace, filtered reviews under 5 tokens or &lt;90% ASCII characters, and balanced classes to 2,499 Negative / 2,499 Positive (4,998 total).</li>
          <li><strong>Leakage-Free Fixed Splits:</strong> Stratified 70% / 15% / 15% split with seed 42 gave 3,498 train, 750 validation, and 750 held-out test reviews shared identically across both models.</li>
          <li><strong>Train-Only Vocabulary:</strong> Regex tokenization (<code className="font-mono">[a-z0-9&apos;]+|[!?]</code>) built a 4,747-token vocabulary (min frequency 2) strictly from the training split, padded/truncated to 80 tokens.</li>
          <li><strong>Dataset Challenges:</strong> Real reviews are long (median 63 tokens, 90th percentile 93, max 292), contain typos and slang, and occasionally exhibit star-rating noise (e.g., a 4-star review whose edited text complains <em>&ldquo;I&apos;m giving it one star&rdquo;</em>).</li>
        </ul>
      </section>

      <section className="space-y-3">
        <h2 className="text-xl font-bold text-slate-900">3. Architectures & Training From Scratch</h2>
        <p className="text-sm leading-relaxed text-slate-700">
          Both models were implemented from scratch in pure NumPy (explicit forward pass and Backpropagation Through Time, verified via finite-difference gradient checks with relative error &lt; 4e-6) without pretrained embeddings or transformer backbones. Both share a 48-dimensional randomly initialized embedding layer, 64 hidden units, dropout 0.30, Adam optimizer (lr=0.0025, weight decay=1e-4), gradient clipping at 1.0, and 18 training epochs.
        </p>
        <div className="grid gap-4 sm:grid-cols-2 text-sm">
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <h3 className="font-bold text-slate-900">Basic Vanilla RNN (235,153 params)</h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Computes <code className="font-mono">h_t = tanh(x_t W_ih + h_&#123;t-1&#125; W_hh + b_h)</code> with orthogonal recurrent initialization and padding masks so trailing PAD tokens preserve the last real hidden state.
            </p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <h3 className="font-bold text-slate-900">LSTM Network (256,849 params)</h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Uses input, forget (bias initialized to +1.0), candidate, and output gates to maintain an additive cell state <code className="font-mono">c_t = f_t ⊙ c_&#123;t-1&#125; + i_t ⊙ g_t</code>, mitigating vanishing gradients over long sequences.
            </p>
          </div>
        </div>
        <p className="text-sm leading-relaxed text-slate-700">
          <strong>Training Challenges:</strong> On 3,498 training samples, both models quickly memorize training data after Epoch 6 (reaching ~98–99% train accuracy by Epoch 18). Vanilla RNN validation accuracy fluctuated sharply (dropping to 70.27% at Epoch 5), whereas LSTM reached its lowest validation loss (0.4098) and peak validation F1 (0.8273) cleanly at Epoch 4. Early stopping via best validation F1 checkpointing prevented overfitting on the held-out test set.
        </p>
      </section>

      <section className="space-y-4">
        <h2 className="text-xl font-bold text-slate-900">4. Held-Out Test Results & Training Curves</h2>
        <img
          src="/images/training_curves.png"
          alt="Training and validation loss/accuracy curves and held-out test comparison"
          className="w-full rounded-xl border border-slate-200"
        />
        <div className="overflow-hidden rounded-xl border border-slate-200">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-50 text-xs font-semibold uppercase text-slate-500">
              <tr>
                <th className="px-4 py-2.5">Model</th>
                <th className="px-4 py-2.5">Accuracy</th>
                <th className="px-4 py-2.5">Precision</th>
                <th className="px-4 py-2.5">Recall</th>
                <th className="px-4 py-2.5">F1-Score</th>
                <th className="px-4 py-2.5">ROC-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              <tr>
                <td className="px-4 py-2.5 font-semibold">Vanilla RNN</td>
                <td className="px-4 py-2.5 font-mono">{(rnn.accuracy * 100).toFixed(2)}%</td>
                <td className="px-4 py-2.5 font-mono">{(rnn.precision * 100).toFixed(2)}%</td>
                <td className="px-4 py-2.5 font-mono">{(rnn.recall * 100).toFixed(2)}%</td>
                <td className="px-4 py-2.5 font-mono">{(rnn.f1 * 100).toFixed(2)}%</td>
                <td className="px-4 py-2.5 font-mono">{rnn.roc_auc.toFixed(4)}</td>
              </tr>
              <tr className="bg-blue-50/40">
                <td className="px-4 py-2.5 font-semibold text-blue-900">LSTM</td>
                <td className="px-4 py-2.5 font-mono font-bold text-blue-900">{(lstm.accuracy * 100).toFixed(2)}%</td>
                <td className="px-4 py-2.5 font-mono font-bold text-blue-900">{(lstm.precision * 100).toFixed(2)}%</td>
                <td className="px-4 py-2.5 font-mono font-bold text-blue-900">{(lstm.recall * 100).toFixed(2)}%</td>
                <td className="px-4 py-2.5 font-mono font-bold text-blue-900">{(lstm.f1 * 100).toFixed(2)}%</td>
                <td className="px-4 py-2.5 font-mono font-bold text-blue-900">{lstm.roc_auc.toFixed(4)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="space-y-3">
        <h2 className="text-xl font-bold text-slate-900">5. Where Each Model Performed Well or Struggled</h2>
        <ul className="list-disc space-y-2 pl-5 text-sm text-slate-700">
          <li><strong>Short, Direct Reviews (5–15 tokens):</strong> Both performed strongly (RNN 96.15%, LSTM 100.0%). Clear sentiment tokens dominate without needing long memory.</li>
          <li><strong>Long, Contrastive Reviews (36+ tokens):</strong> LSTM outperformed RNN (83.77% vs. 81.17% accuracy, +0.050 ROC-AUC overall). For instance, on a 101-token eBay review opening with <em>&ldquo;App is really good for buying but if you are a seller prepare for some kind of BS...&rdquo;</em>, Vanilla RNN gave 97.49% Positive while LSTM correctly predicted Negative (41.01% Positive).</li>
          <li><strong>Shared Failure Cases:</strong> Reviews exceeding the 80-token window whose decisive verdict appears at the very end (e.g., a 114-token AliExpress dispute ending with <em>&ldquo;that&apos;s it for me...&rdquo;</em>) and mislabeled user ratings (e.g., a 4-star Walmart review stating <em>&ldquo;I&apos;m giving it one star&rdquo;</em>) caused both models to misclassify.</li>
        </ul>
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600">
          <strong>Sample Highlighted Test Cases ({example_predictions.length} curated):</strong> Inspect all curated examples interactively on the{" "}
          <Link href="/" className="font-semibold text-blue-600 hover:underline">
            main demo page
          </Link>
          .
        </div>
      </section>
    </article>
  );
}
