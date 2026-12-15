"use client";

import { useState } from "react";

export interface ExamplePrediction {
  category: string;
  app_name: string;
  rating: number;
  true_label: "Positive" | "Negative";
  token_count: number;
  review_text: string;
  rnn_pred: "Positive" | "Negative";
  rnn_prob_positive: number;
  lstm_pred: "Positive" | "Negative";
  lstm_prob_positive: number;
}

const FILTERS = [
  "All",
  "LSTM Correct / RNN Failed",
  "Both Correct",
  "RNN Correct / LSTM Failed",
  "Both Struggled",
];

export function ExampleShowcase({ examples }: { examples: ExamplePrediction[] }) {
  const [filter, setFilter] = useState("All");

  const visible = examples.filter((ex) => {
    if (filter === "All") return true;
    if (filter === "Both Correct") return ex.category.startsWith("Both Correct");
    return ex.category === filter;
  });

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900">
            Held-Out Test Example Predictions
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Real reviews from the held-out test set illustrating where Vanilla RNN fails on long-range contrast and where both models face noisy labels.
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {FILTERS.map((f) => (
            <button
              key={f}
              type="button"
              onClick={() => setFilter(f)}
              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                filter === f
                  ? "bg-slate-900 text-white"
                  : "border border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100"
              }`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-5 grid gap-4 md:grid-cols-2">
        {visible.map((ex, idx) => {
          const rnnCorrect = ex.rnn_pred === ex.true_label;
          const lstmCorrect = ex.lstm_pred === ex.true_label;
          return (
            <div
              key={`${ex.app_name}-${idx}`}
              className="flex flex-col justify-between rounded-xl border border-slate-200 bg-slate-50/70 p-4"
            >
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="rounded-full bg-slate-200 px-2.5 py-0.5 text-[11px] font-semibold text-slate-700">
                    {ex.category}
                  </span>
                  <span className="text-xs text-slate-500">
                    {ex.app_name} · {ex.rating}★ · {ex.token_count} tokens
                  </span>
                </div>

                <p className="mt-3 text-sm leading-relaxed text-slate-800">
                  &ldquo;{ex.review_text}&rdquo;
                </p>
              </div>

              <div className="mt-4 grid grid-cols-3 gap-2 border-t border-slate-200 pt-3 text-xs">
                <div>
                  <div className="text-slate-500">Ground Truth</div>
                  <div className="mt-0.5 font-bold text-slate-900">{ex.true_label}</div>
                </div>
                <div>
                  <div className="text-slate-500">Vanilla RNN</div>
                  <div
                    className={`mt-0.5 font-bold ${
                      rnnCorrect ? "text-emerald-700" : "text-rose-700"
                    }`}
                  >
                    {ex.rnn_pred} ({(ex.rnn_prob_positive * 100).toFixed(1)}%)
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">LSTM</div>
                  <div
                    className={`mt-0.5 font-bold ${
                      lstmCorrect ? "text-emerald-700" : "text-rose-700"
                    }`}
                  >
                    {ex.lstm_pred} ({(ex.lstm_prob_positive * 100).toFixed(1)}%)
                  </div>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
