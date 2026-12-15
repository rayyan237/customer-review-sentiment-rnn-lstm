"use client";

import { useEffect, useMemo, useState } from "react";
import { Sparkles, AlertCircle, CheckCircle2, XCircle, Loader2 } from "lucide-react";
import {
  WeightsBundle,
  encodeTokens,
  predictLSTM,
  predictVanillaRNN,
} from "@/lib/inference";

const SAMPLE_REVIEWS = [
  {
    label: "Delayed Contrast (LSTM Wins)",
    text: "App is really good for buying but if you are a seller prepare for some kind of BS from eBay. I have only ever had problems selling on eBay and it was always from them not a customer. I just put something for sale and it goes against there terms so they delete it.",
  },
  {
    label: "Clear Positive",
    text: "Ebay app is a very easy app to navigate through! I can always find the items I am looking for at a good price with usually quick shipping! Thank you!",
  },
  {
    label: "Clear Negative",
    text: "Canceled Prime a while back, and since then I have to pay for next day delivery. Problem is, they don't deliver next day, tracking has become useless, and no one shows up.",
  },
  {
    label: "Mixed / Early Praise, Late Complaint",
    text: "I really loved the sleek packaging and fast checkout at first, however after just two days the item stopped working and customer support refused my refund completely.",
  },
];

export function LivePredictor() {
  const [weights, setWeights] = useState<WeightsBundle | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [text, setText] = useState(SAMPLE_REVIEWS[0].text);

  useEffect(() => {
    let cancelled = false;
    fetch("/data/model_weights.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data: WeightsBundle) => {
        if (!cancelled) {
          setWeights(data);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(`Could not load model weights: ${String(err)}`);
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const prediction = useMemo(() => {
    if (!weights || !text.trim()) return null;
    const encoded = encodeTokens(text, weights.token_to_id, weights.max_seq_len);
    if (encoded.ids.length === 0) return null;
    const rnn = predictVanillaRNN(encoded.ids, weights.rnn);
    const lstm = predictLSTM(encoded.ids, weights.lstm);
    return { encoded, rnn, lstm };
  }, [weights, text]);

  return (
    <section
      id="live-demo"
      className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-blue-50 px-3 py-1 text-xs font-semibold text-blue-700">
            <Sparkles className="h-3.5 w-3.5" />
            Real-Time In-Browser Inference (Trained Weights)
          </span>
          <h2 className="mt-2 text-xl font-bold text-slate-900">
            Live Side-by-Side Sentiment Comparison
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Enter any customer review below or load a preset. Both the Vanilla RNN and LSTM run live using the exact weights trained from scratch on our collected dataset.
          </p>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap gap-2">
        {SAMPLE_REVIEWS.map((sample) => (
          <button
            key={sample.label}
            type="button"
            onClick={() => setText(sample.text)}
            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700"
          >
            {sample.label}
          </button>
        ))}
      </div>

      <div className="mt-4">
        <textarea
          rows={4}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Type or paste a customer review to compare Vanilla RNN vs. LSTM..."
          className="w-full rounded-xl border border-slate-300 bg-slate-50 p-3.5 text-sm text-slate-900 outline-none transition focus:border-blue-500 focus:bg-white focus:ring-2 focus:ring-blue-100"
        />
      </div>

      {loading && (
        <div className="mt-6 flex items-center gap-2 text-sm text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin" />
          Loading exported RNN & LSTM weights...
        </div>
      )}

      {error && (
        <div className="mt-4 flex items-center gap-2 rounded-lg bg-red-50 p-3 text-sm text-red-700">
          <AlertCircle className="h-4 w-4" />
          {error}
        </div>
      )}

      {!loading && !error && prediction && (
        <>
          <div className="mt-5 grid gap-4 md:grid-cols-2">
            {[
              {
                title: "Basic Vanilla RNN",
                subtitle: "Elman tanh recurrence · 235,153 params",
                accent: "amber",
                res: prediction.rnn,
              },
              {
                title: "LSTM (Long Short-Term Memory)",
                subtitle: "Gated cell + hidden state · 256,849 params",
                accent: "blue",
                res: prediction.lstm,
              },
            ].map(({ title, subtitle, accent, res }) => {
              const isPos = res.label === "Positive";
              return (
                <div
                  key={title}
                  className="rounded-xl border border-slate-200 bg-slate-50/70 p-4"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-bold text-slate-900">{title}</h3>
                      <p className="text-xs text-slate-500">{subtitle}</p>
                    </div>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-bold ${
                        isPos
                          ? "bg-emerald-100 text-emerald-800"
                          : "bg-rose-100 text-rose-800"
                      }`}
                    >
                      {isPos ? (
                        <CheckCircle2 className="h-3.5 w-3.5" />
                      ) : (
                        <XCircle className="h-3.5 w-3.5" />
                      )}
                      {res.label}
                    </span>
                  </div>

                  <div className="mt-4">
                    <div className="flex justify-between text-xs font-medium text-slate-600">
                      <span>Positive Probability</span>
                      <span className="font-mono font-bold text-slate-900">
                        {(res.positiveProb * 100).toFixed(2)}%
                      </span>
                    </div>
                    <div className="mt-1.5 h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          accent === "blue" ? "bg-blue-600" : "bg-amber-500"
                        }`}
                        style={{ width: `${Math.round(res.positiveProb * 100)}%` }}
                      />
                    </div>
                    <div className="mt-2 flex justify-between text-[11px] text-slate-500">
                      <span>Confidence: {(res.confidence * 100).toFixed(1)}%</span>
                      <span>Inference: {res.latencyMs.toFixed(2)} ms</span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
              <span>
                <strong>Tokenized Input:</strong> {prediction.encoded.details.length} /{" "}
                {weights?.max_seq_len} tokens
                {prediction.encoded.truncatedCount > 0 &&
                  ` (${prediction.encoded.truncatedCount} truncated)`}
              </span>
              <span>
                <span className="inline-block h-2 w-2 rounded-full bg-emerald-500 mr-1" />
                In vocab
                <span className="inline-block h-2 w-2 rounded-full bg-slate-400 ml-3 mr-1" />
                &lt;UNK&gt;
              </span>
            </div>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {prediction.encoded.details.slice(0, 45).map((tok, i) => (
                <span
                  key={`${tok.token}-${i}`}
                  title={`Vocab ID: ${tok.id}`}
                  className={`rounded px-1.5 py-0.5 font-mono text-[11px] ${
                    tok.known
                      ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
                      : "bg-slate-200 text-slate-600 border border-slate-300"
                  }`}
                >
                  {tok.token}
                </span>
              ))}
              {prediction.encoded.details.length > 45 && (
                <span className="px-1.5 py-0.5 text-[11px] text-slate-500">
                  +{prediction.encoded.details.length - 45} more tokens
                </span>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
