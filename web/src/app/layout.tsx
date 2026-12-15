import type { Metadata } from "next";
import "./globals.css";
import { Navbar } from "@/components/Navbar";

export const metadata: Metadata = {
  title: "Customer Review Sentiment | Vanilla RNN vs. LSTM From Scratch",
  description:
    "Deep Learning Semester Project comparing from-scratch Vanilla RNN and LSTM models on self-collected customer reviews.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased">
        <Navbar />
        <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6 lg:px-8">
          {children}
        </main>
        <footer className="border-t border-slate-200 bg-white py-6 text-center text-sm text-slate-500">
          Deep Learning Semester Project · Customer Review Sentiment (Vanilla RNN vs. LSTM From Scratch)
        </footer>
      </body>
    </html>
  );
}
