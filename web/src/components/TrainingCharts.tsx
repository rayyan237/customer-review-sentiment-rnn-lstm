"use client";

import { useState } from "react";

interface EpochPoint {
  epoch: number;
  train_loss: number;
  train_acc: number;
  val_loss: number;
  val_acc: number;
  val_f1: number;
}

interface TrainingChartsProps {
  rnnHistory: EpochPoint[];
  lstmHistory: EpochPoint[];
}

function CurveSvg({
  title,
  yLabel,
  minY,
  maxY,
  rnnHistory,
  lstmHistory,
  metricKeyTrain,
  metricKeyVal,
}: {
  title: string;
  yLabel: string;
  minY: number;
  maxY: number;
  rnnHistory: EpochPoint[];
  lstmHistory: EpochPoint[];
  metricKeyTrain: "train_loss" | "train_acc";
  metricKeyVal: "val_loss" | "val_acc";
}) {
  const [hoverEpoch, setHoverEpoch] = useState<number | null>(null);

  const W = 520;
  const H = 260;
  const padL = 46;
  const padR = 16;
  const padT = 20;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const n = rnnHistory.length;

  const toX = (epoch: number) => padL + ((epoch - 1) / Math.max(1, n - 1)) * plotW;
  const toY = (val: number) =>
    padT + (1 - (val - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const buildPath = (rows: EpochPoint[], key: keyof EpochPoint) =>
    rows
      .map((r, i) => `${i === 0 ? "M" : "L"} ${toX(r.epoch).toFixed(1)} ${toY(Number(r[key])).toFixed(1)}`)
      .join(" ");

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + t * (maxY - minY));
  const activeRnn = hoverEpoch ? rnnHistory[hoverEpoch - 1] : null;
  const activeLstm = hoverEpoch ? lstmHistory[hoverEpoch - 1] : null;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-bold text-slate-900">{title}</h3>
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-600">
          <span className="inline-flex items-center gap-1">
            <span className="h-0.5 w-3 bg-amber-500 inline-block" /> RNN Val
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-0.5 w-3 border-t-2 border-dashed border-amber-500 inline-block" /> RNN Train
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-0.5 w-3 bg-blue-600 inline-block" /> LSTM Val
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-0.5 w-3 border-t-2 border-dashed border-blue-600 inline-block" /> LSTM Train
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 w-full overflow-visible">
        {yTicks.map((tick) => {
          const y = toY(tick);
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text x={padL - 8} y={y + 3} textAnchor="end" fontSize="10" fill="#64748b">
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {[1, 4, 8, 12, 15, 18].map((ep) => (
          <text
            key={ep}
            x={toX(ep)}
            y={H - 10}
            textAnchor="middle"
            fontSize="10"
            fill="#64748b"
          >
            E{ep}
          </text>
        ))}

        <text
          x={14}
          y={padT + plotH / 2}
          transform={`rotate(-90 14 ${padT + plotH / 2})`}
          textAnchor="middle"
          fontSize="10"
          fill="#64748b"
        >
          {yLabel}
        </text>

        <path
          d={buildPath(rnnHistory, metricKeyTrain)}
          fill="none"
          stroke="#f59e0b"
          strokeWidth="1.6"
          strokeDasharray="4 4"
          opacity="0.75"
        />
        <path
          d={buildPath(lstmHistory, metricKeyTrain)}
          fill="none"
          stroke="#2563eb"
          strokeWidth="1.6"
          strokeDasharray="4 4"
          opacity="0.75"
        />
        <path d={buildPath(rnnHistory, metricKeyVal)} fill="none" stroke="#d97706" strokeWidth="2.4" />
        <path d={buildPath(lstmHistory, metricKeyVal)} fill="none" stroke="#2563eb" strokeWidth="2.4" />

        {hoverEpoch && (
          <line
            x1={toX(hoverEpoch)}
            y1={padT}
            x2={toX(hoverEpoch)}
            y2={H - padB}
            stroke="#94a3b8"
            strokeDasharray="2 2"
          />
        )}

        {rnnHistory.map((pt) => (
          <rect
            key={pt.epoch}
            x={toX(pt.epoch) - plotW / (2 * n)}
            y={padT}
            width={plotW / n}
            height={plotH}
            fill="transparent"
            onMouseEnter={() => setHoverEpoch(pt.epoch)}
            onMouseLeave={() => setHoverEpoch(null)}
          />
        ))}
      </svg>

      <div className="mt-2 min-h-[20px] text-xs text-slate-600">
        {activeRnn && activeLstm ? (
          <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono">
            <span className="font-semibold text-slate-900">Epoch {activeRnn.epoch}:</span>
            <span className="text-amber-700">
              RNN train={Number(activeRnn[metricKeyTrain]).toFixed(3)} / val={Number(activeRnn[metricKeyVal]).toFixed(3)}
            </span>
            <span className="text-blue-700">
              LSTM train={Number(activeLstm[metricKeyTrain]).toFixed(3)} / val={Number(activeLstm[metricKeyVal]).toFixed(3)}
            </span>
          </div>
        ) : (
          <span className="text-slate-400">Hover over any epoch to inspect exact training & validation values.</span>
        )}
      </div>
    </div>
  );
}

export function TrainingCharts({ rnnHistory, lstmHistory }: TrainingChartsProps) {
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <CurveSvg
        title="Training & Validation Loss (BCE)"
        yLabel="BCE Loss"
        minY={0}
        maxY={1.1}
        rnnHistory={rnnHistory}
        lstmHistory={lstmHistory}
        metricKeyTrain="train_loss"
        metricKeyVal="val_loss"
      />
      <CurveSvg
        title="Training & Validation Accuracy"
        yLabel="Accuracy"
        minY={0.5}
        maxY={1.0}
        rnnHistory={rnnHistory}
        lstmHistory={lstmHistory}
        metricKeyTrain="train_acc"
        metricKeyVal="val_acc"
      />
    </div>
  );
}
