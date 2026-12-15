import Link from "next/link";
import {
  Database,
  GitBranch,
  Layers,
  FileText,
  Youtube,
  Linkedin,
  ExternalLink,
  CheckCircle,
} from "lucide-react";
import dashboardData from "@/data/dashboard_data.json";
import { PROJECT_LINKS, isPlaceholderUrl } from "@/config/projectLinks";
import { LivePredictor } from "@/components/LivePredictor";
import { TrainingCharts } from "@/components/TrainingCharts";
import { ExampleShowcase, ExamplePrediction } from "@/components/ExampleShowcase";

export default function HomePage() {
  const { dataset_summary, collection_metadata, training_history, metrics, example_predictions } =
    dashboardData;
  const rnn = metrics.rnn;
  const lstm = metrics.lstm;

  const resourceCards = [
    {
      title: "GitHub Repository",
      desc: "Source code, dataset collector, fixed splits & weights",
      href: PROJECT_LINKS.githubRepo,
      external: true,
      icon: GitBranch,
      badge: isPlaceholderUrl(PROJECT_LINKS.githubRepo) ? "Set URL in config" : "Public Repo",
    },
    {
      title: "Project Report",
      desc: "Dataset challenges, RNN vs. LSTM architectures & results",
      href: PROJECT_LINKS.reportPath,
      external: false,
      icon: FileText,
      badge: "Read Report",
    },
    {
      title: "Presentation & Video",
      desc: "Narrated walkthrough slides & YouTube presentation",
      href: PROJECT_LINKS.presentationPath,
      external: false,
      icon: Youtube,
      badge: isPlaceholderUrl(PROJECT_LINKS.youtubeVideo) ? "Slides + Embed" : "Watch Video",
    },
    {
      title: "LinkedIn Showcase",
      desc: "Project summary post, visual results & instructor tag",
      href: PROJECT_LINKS.linkedinPost,
      external: true,
      icon: Linkedin,
      badge: isPlaceholderUrl(PROJECT_LINKS.linkedinPost) ? "Set URL in config" : "View Post",
    },
  ];

  const metricRows = [
    { label: "Accuracy", rnn: `${(rnn.accuracy * 100).toFixed(2)}%`, lstm: `${(lstm.accuracy * 100).toFixed(2)}%`, winner: "lstm" },
    { label: "Precision", rnn: `${(rnn.precision * 100).toFixed(2)}%`, lstm: `${(lstm.precision * 100).toFixed(2)}%`, winner: "lstm" },
    { label: "Recall", rnn: `${(rnn.recall * 100).toFixed(2)}%`, lstm: `${(lstm.recall * 100).toFixed(2)}%`, winner: "tie" },
    { label: "F1-Score", rnn: `${(rnn.f1 * 100).toFixed(2)}%`, lstm: `${(lstm.f1 * 100).toFixed(2)}%`, winner: "lstm" },
    { label: "ROC-AUC", rnn: rnn.roc_auc.toFixed(4), lstm: lstm.roc_auc.toFixed(4), winner: "lstm" },
    { label: "Best Epoch (Val F1)", rnn: `Epoch ${rnn.best_epoch}`, lstm: `Epoch ${lstm.best_epoch}`, winner: "lstm" },
    { label: "Parameters", rnn: rnn.param_count.toLocaleString(), lstm: lstm.param_count.toLocaleString(), winner: "info" },
  ];

  return (
    <div className="space-y-8">
      {/* Hero */}
      <section className="rounded-2xl border border-slate-200 bg-gradient-to-br from-slate-900 via-slate-900 to-blue-950 p-7 text-white shadow-sm">
        <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-blue-200">
          <span className="rounded-full bg-blue-500/20 px-3 py-1 border border-blue-400/30">
            Deep Learning Semester Project
          </span>
          <span className="rounded-full bg-white/10 px-3 py-1">
            Self-Collected Dataset · {dataset_summary.balanced_total.toLocaleString()} Reviews
          </span>
          <span className="rounded-full bg-white/10 px-3 py-1">
            Trained From Scratch (NumPy BPTT)
          </span>
        </div>

        <h1 className="mt-4 text-3xl font-extrabold tracking-tight sm:text-4xl">
          Customer Review Sentiment Classification:
          <span className="block text-blue-300">Vanilla RNN vs. LSTM From Scratch</span>
        </h1>

        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-slate-300 sm:text-base">
          An end-to-end sequence modeling comparison built without pretrained language models. We collected{" "}
          {collection_metadata.total_raw_rows.toLocaleString()} real customer reviews across five major shopping apps, enforced identical leakage-free train/validation/test splits, trained both a Vanilla RNN and an LSTM from scratch using explicit Backpropagation Through Time, and deployed the trained weights live here.
        </p>

        <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {resourceCards.map((card) => {
            const Icon = card.icon;
            const inner = (
              <div className="flex h-full flex-col justify-between rounded-xl border border-white/15 bg-white/10 p-3.5 transition hover:bg-white/15">
                <div className="flex items-center justify-between">
                  <Icon className="h-4 w-4 text-blue-300" />
                  <span className="inline-flex items-center gap-1 rounded bg-white/10 px-2 py-0.5 text-[10px] font-semibold text-slate-200">
                    {card.badge}
                    {card.external && <ExternalLink className="h-2.5 w-2.5" />}
                  </span>
                </div>
                <div className="mt-2.5">
                  <div className="text-sm font-bold text-white">{card.title}</div>
                  <div className="mt-0.5 text-xs text-slate-300">{card.desc}</div>
                </div>
              </div>
            );
            return card.external ? (
              <a key={card.title} href={card.href} target="_blank" rel="noreferrer">
                {inner}
              </a>
            ) : (
              <Link key={card.title} href={card.href}>
                {inner}
              </Link>
            );
          })}
        </div>
      </section>

      {/* Live Inference Demo */}
      <LivePredictor />

      {/* Benchmark & Curves */}
      <section className="space-y-5 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div>
          <h2 className="text-xl font-bold text-slate-900">
            Held-Out Test Evaluation & Training Dynamics
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Both architectures were trained with identical embeddings (48-d), hidden size (64), dropout (0.30), vocabulary (4,747 tokens), and fixed splits (3,498 train / 750 val / {metrics.test_set_size} test).
          </p>
        </div>

        <TrainingCharts
          rnnHistory={training_history.rnn.history}
          lstmHistory={training_history.lstm.history}
        />

        <div className="grid gap-6 lg:grid-cols-3">
          {/* Metrics Table */}
          <div className="lg:col-span-2 overflow-hidden rounded-xl border border-slate-200">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">Metric (Test N={metrics.test_set_size})</th>
                  <th className="px-4 py-3 text-amber-700">Vanilla RNN</th>
                  <th className="px-4 py-3 text-blue-700">LSTM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 bg-white">
                {metricRows.map((row) => (
                  <tr key={row.label}>
                    <td className="px-4 py-2.5 font-medium text-slate-800">{row.label}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-700">{row.rnn}</td>
                    <td className="px-4 py-2.5 font-mono font-bold text-slate-900">
                      <span className="inline-flex items-center gap-1.5">
                        {row.lstm}
                        {row.winner === "lstm" && (
                          <CheckCircle className="h-3.5 w-3.5 text-blue-600" />
                        )}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Length Breakdown + Confusion Matrix */}
          <div className="space-y-4">
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
              <h3 className="text-sm font-bold text-slate-900">
                Accuracy by Review Length
              </h3>
              <p className="mt-0.5 text-xs text-slate-500">
                LSTM retains context across longer reviews.
              </p>
              <div className="mt-3 space-y-2.5 text-xs">
                {[
                  { label: "Short (5–15 tokens, n=26)", r: rnn.by_length.short_5_15.accuracy, l: lstm.by_length.short_5_15.accuracy },
                  { label: "Medium (16–35 tokens, n=108)", r: rnn.by_length.medium_16_35.accuracy, l: lstm.by_length.medium_16_35.accuracy },
                  { label: "Long (36+ tokens, n=616)", r: rnn.by_length.long_36_plus.accuracy, l: lstm.by_length.long_36_plus.accuracy },
                ].map((b) => (
                  <div key={b.label} className="rounded-lg bg-white p-2.5 border border-slate-200">
                    <div className="font-medium text-slate-700">{b.label}</div>
                    <div className="mt-1 flex justify-between font-mono">
                      <span className="text-amber-700">RNN: {(b.r * 100).toFixed(1)}%</span>
                      <span className="font-bold text-blue-700">LSTM: {(b.l * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs">
              <h3 className="text-sm font-bold text-slate-900">Confusion Matrices</h3>
              <div className="mt-2 grid grid-cols-2 gap-3">
                {[
                  { name: "Vanilla RNN", cm: rnn.confusion_matrix },
                  { name: "LSTM", cm: lstm.confusion_matrix },
                ].map((item) => (
                  <div key={item.name} className="rounded-lg bg-white p-2.5 border border-slate-200">
                    <div className="font-semibold text-slate-800">{item.name}</div>
                    <div className="mt-1.5 grid grid-cols-2 gap-1 text-center font-mono">
                      <div className="rounded bg-emerald-50 p-1 text-emerald-800" title="True Negative">
                        TN {item.cm[0][0]}
                      </div>
                      <div className="rounded bg-rose-50 p-1 text-rose-800" title="False Positive">
                        FP {item.cm[0][1]}
                      </div>
                      <div className="rounded bg-rose-50 p-1 text-rose-800" title="False Negative">
                        FN {item.cm[1][0]}
                      </div>
                      <div className="rounded bg-emerald-50 p-1 text-emerald-800" title="True Positive">
                        TP {item.cm[1][1]}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Curated Example Predictions */}
      <ExampleShowcase examples={example_predictions as ExamplePrediction[]} />

      {/* Dataset & Architecture Details */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex items-center gap-2 text-blue-700">
            <Database className="h-5 w-5" />
            <h2 className="text-lg font-bold text-slate-900">
              Self-Collected Dataset Details
            </h2>
          </div>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">
            Reviews were gathered programmatically via <code className="rounded bg-slate-100 px-1 py-0.5 text-xs">google-play-scraper</code> from five consumer shopping apps (Amazon Shopping, eBay, Walmart, AliExpress, and Temu), sampling 250 reviews each across 1, 2, 4, and 5 stars.
          </p>
          <dl className="mt-4 grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
              <dt className="text-slate-500">Raw → Balanced Clean</dt>
              <dd className="mt-0.5 text-sm font-bold text-slate-900">
                {dataset_summary.raw_count.toLocaleString()} → {dataset_summary.balanced_total.toLocaleString()}
              </dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
              <dt className="text-slate-500">Fixed Splits (70/15/15)</dt>
              <dd className="mt-0.5 text-sm font-bold text-slate-900">
                3,498 / 750 / 750
              </dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
              <dt className="text-slate-500">Median / Mean Length</dt>
              <dd className="mt-0.5 text-sm font-bold text-slate-900">
                {dataset_summary.token_length_stats.median} / {dataset_summary.token_length_stats.mean} tokens
              </dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
              <dt className="text-slate-500">Train-Only Vocab</dt>
              <dd className="mt-0.5 text-sm font-bold text-slate-900">
                {dataset_summary.vocab_size.toLocaleString()} tokens (max len {dataset_summary.max_seq_len})
              </dd>
            </div>
          </dl>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex items-center gap-2 text-blue-700">
            <Layers className="h-5 w-5" />
            <h2 className="text-lg font-bold text-slate-900">
              From-Scratch Architectures & Findings
            </h2>
          </div>
          <div className="mt-3 space-y-3 text-sm text-slate-600">
            <div className="rounded-xl border border-amber-200 bg-amber-50/60 p-3.5">
              <div className="font-bold text-amber-900">Basic Vanilla RNN (82.13% Test Acc)</div>
              <p className="mt-1 text-xs leading-relaxed text-amber-900/80">
                Updates a single hidden state via <code className="font-mono">h_t = tanh(x_t W_ih + h_&#123;t-1&#125; W_hh + b)</code>. Performs strongly on short, explicit reviews (96.2%) but suffers from vanishing gradients on long multi-clause complaints, often latching onto early positive phrases.
              </p>
            </div>
            <div className="rounded-xl border border-blue-200 bg-blue-50/60 p-3.5">
              <div className="font-bold text-blue-900">LSTM (84.53% Test Acc · 0.9136 AUC)</div>
              <p className="mt-1 text-xs leading-relaxed text-blue-900/80">
                Maintains an additive cell state <code className="font-mono">c_t = f_t ⊙ c_&#123;t-1&#125; + i_t ⊙ g_t</code> with forget bias initialized to +1.0. Converges faster (best val F1 at Epoch 4 vs. 6), cuts false positives from 73 to 55, and beats RNN on 36+ token reviews.
              </p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
