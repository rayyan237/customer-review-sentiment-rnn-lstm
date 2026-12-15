"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Github, FileText, Youtube, Linkedin, Cpu } from "lucide-react";
import { PROJECT_LINKS } from "@/config/projectLinks";

export function Navbar() {
  const pathname = usePathname();

  const navLink = (href: string, label: string) => {
    const active = pathname === href;
    return (
      <Link
        href={href}
        className={`rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${
          active
            ? "bg-slate-900 text-white"
            : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
        }`}
      >
        {label}
      </Link>
    );
  };

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6 lg:px-8">
        <Link href="/" className="flex items-center gap-2.5">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600 text-white shadow-sm">
            <Cpu className="h-5 w-5" />
          </span>
          <div>
            <div className="text-sm font-bold tracking-tight text-slate-900">
              ReviewSentiment<span className="text-blue-600">Lab</span>
            </div>
            <div className="text-[11px] text-slate-500">
              Vanilla RNN vs. LSTM From Scratch
            </div>
          </div>
        </Link>

        <nav className="flex flex-wrap items-center gap-1.5">
          {navLink("/", "Demo & Benchmarks")}
          {navLink("/report", "Project Report")}
          {navLink("/presentation", "Slides & Video")}
        </nav>

        <div className="flex items-center gap-2">
          <a
            href={PROJECT_LINKS.githubRepo}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <Github className="h-3.5 w-3.5" />
            GitHub
          </a>
          <Link
            href={PROJECT_LINKS.reportPath}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <FileText className="h-3.5 w-3.5" />
            Report
          </Link>
          <a
            href={PROJECT_LINKS.youtubeVideo}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs font-medium text-red-700 hover:bg-red-100"
          >
            <Youtube className="h-3.5 w-3.5" />
            Video
          </a>
          <a
            href={PROJECT_LINKS.linkedinPost}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50 px-2.5 py-1.5 text-xs font-medium text-blue-700 hover:bg-blue-100"
          >
            <Linkedin className="h-3.5 w-3.5" />
            LinkedIn
          </a>
        </div>
      </div>
    </header>
  );
}
