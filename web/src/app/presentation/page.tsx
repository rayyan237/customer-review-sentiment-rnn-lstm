import Link from "next/link";
import { ArrowLeft, Youtube, Presentation, ExternalLink } from "lucide-react";
import { PROJECT_LINKS, isPlaceholderUrl } from "@/config/projectLinks";

const SLIDES = [
  { num: 1, title: "Title & Problem Statement", summary: "Binary sentiment classification on real multi-sentence customer reviews." },
  { num: 2, title: "Primary Dataset Collection", summary: "5,000 Google Play reviews across Amazon, eBay, Walmart, AliExpress & Temu." },
  { num: 3, title: "Preparation & Leakage-Free Splits", summary: "Balanced 4,998 reviews, fixed 70/15/15 splits, train-only 4,747-token vocab." },
  { num: 4, title: "Dataset Challenges", summary: "Long tails (median 63 tokens), slang/typos, delayed negation, and rating noise." },
  { num: 5, title: "Vanilla RNN From Scratch", summary: "Elman tanh recurrence equations, orthogonal W_hh, and manual NumPy BPTT." },
  { num: 6, title: "LSTM From Scratch", summary: "Forget (+1 bias), input, candidate, and output gates preserving cell state." },
  { num: 7, title: "Training Curves & Challenges", summary: "Epoch-by-epoch loss/accuracy, early stopping (RNN Ep 6 vs. LSTM Ep 4)." },
  { num: 8, title: "Held-Out Test Comparison", summary: "LSTM 84.53% acc / 0.9136 AUC vs. RNN 82.13% acc / 0.8636 AUC." },
  { num: 9, title: "Qualitative Error Analysis", summary: "Where LSTM beats RNN on 100-token contrast reviews, and noisy-label failures." },
  { num: 10, title: "Live Vercel Demo & Conclusion", summary: "Real-time TypeScript inference using exported weights + key takeaways." },
];

function getYoutubeEmbedUrl(url: string): string | null {
  if (isPlaceholderUrl(url)) return null;
  const watchMatch = url.match(/[?&]v=([^&]+)/);
  if (watchMatch) return `https://www.youtube.com/embed/${watchMatch[1]}`;
  const shortMatch = url.match(/youtu\.be\/([^?&]+)/);
  if (shortMatch) return `https://www.youtube.com/embed/${shortMatch[1]}`;
  return null;
}

export default function PresentationPage() {
  const embedUrl = getYoutubeEmbedUrl(PROJECT_LINKS.youtubeVideo);

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-blue-600 hover:underline"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to Interactive Demo
        </Link>
        <h1 className="mt-3 text-2xl font-extrabold text-slate-900">
          Narrated Presentation & Slide Deck
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Walkthrough presentation covering dataset collection, from-scratch RNN vs. LSTM implementation, training curves, and live demo.
        </p>

        <div className="mt-5">
          {embedUrl ? (
            <div className="aspect-video w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-900">
              <iframe
                src={embedUrl}
                title="Project Presentation Video"
                className="h-full w-full"
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                allowFullScreen
              />
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 p-8 text-center">
              <Youtube className="h-10 w-10 text-red-600" />
              <h2 className="mt-2 text-base font-bold text-slate-900">
                YouTube Presentation Link Placeholder
              </h2>
              <p className="mt-1 max-w-md text-xs text-slate-600">
                Once you upload your narrated recording to YouTube (Public or Unlisted), set{" "}
                <code className="rounded bg-slate-200 px-1 py-0.5">NEXT_PUBLIC_YOUTUBE_URL</code> in Vercel (or update{" "}
                <code className="rounded bg-slate-200 px-1 py-0.5">web/src/config/projectLinks.ts</code>) to embed the video right here.
              </p>
              <a
                href={PROJECT_LINKS.youtubeVideo}
                target="_blank"
                rel="noreferrer"
                className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-red-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-red-700"
              >
                Open YouTube Link
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
          )}
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2 text-slate-900">
          <Presentation className="h-5 w-5 text-blue-600" />
          <h2 className="text-lg font-bold">10-Slide Presentation Outline</h2>
        </div>
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          {SLIDES.map((s) => (
            <div
              key={s.num}
              className="rounded-xl border border-slate-200 bg-slate-50 p-3.5"
            >
              <div className="text-xs font-bold text-blue-600">Slide {s.num}</div>
              <div className="mt-0.5 text-sm font-bold text-slate-900">{s.title}</div>
              <p className="mt-1 text-xs text-slate-600">{s.summary}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
