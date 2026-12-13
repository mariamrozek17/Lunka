"use client";

import { useSyncExternalStore } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertCircle, CheckCircle2, Gauge, MinusCircle } from "lucide-react";
import { cn } from "@/lib/utils";
import type { Prediction } from "@/types/analysis";

const emptySubscribe = () => () => undefined;

interface ConfidenceChartProps {
  predictions: Prediction[];
  calibrationMethod: string;
  thresholdStrategy: string;
  selectedPathology: string;
  onSelectPathology: (pathology: string) => void;
}

export function ConfidenceChart({
  predictions,
  calibrationMethod,
  thresholdStrategy,
  selectedPathology,
  onSelectPathology,
}: ConfidenceChartProps) {
  const mounted = useSyncExternalStore(
    emptySubscribe,
    () => true,
    () => false,
  );

  const isPlatt = calibrationMethod === "platt_scaling";

  const chartData = predictions.map((p) => ({
    name: p.pathology,
    probPct: Number((p.calibrated_probability * 100).toFixed(1)),
    threshPct: Number((p.threshold * 100).toFixed(1)),
    rawLogit: p.raw_logit,
    tier: p.confidence_tier,
    isPositive: p.is_positive,
  }));

  return (
    <section
      aria-label="Pathology Findings and Calibrated Probabilities"
      data-testid="confidence-chart-panel"
      className="rounded-2xl border border-slate-800 bg-[#111827] p-4 shadow-md"
    >
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <Gauge className="h-4 w-4 text-sky-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              Multi-Label Pathology Probabilities &amp; Thresholds
            </h3>
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {isPlatt
              ? "Post-hoc Platt-calibrated probabilities compared against per-class Youden's J operating points."
              : "Reference baseline: uncalibrated raw sigmoid probabilities compared against native TorchXRayVision operating points."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span
            data-testid="calibration-method-badge"
            className={cn(
              "rounded-lg border px-2.5 py-1 font-mono text-[11px] font-semibold",
              isPlatt
                ? "border-emerald-500/35 bg-emerald-950/50 text-emerald-300"
                : "border-purple-500/35 bg-purple-950/50 text-purple-300",
            )}
          >
            {isPlatt ? "Platt Scaling" : "Raw Sigmoid"}
          </span>
          <span className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-[11px] text-slate-300">
            {thresholdStrategy === "youden_j" ? "Youden's J" : "XRV Native Thr"}
          </span>
        </div>
      </div>

      {/* Detailed Per-Pathology Bars with Exact Threshold Markers */}
      <div className="space-y-2.5">
        {predictions.map((pred) => {
          const probPct = Math.min(100, Math.max(0, pred.calibrated_probability * 100));
          const thrPct = Math.min(100, Math.max(0, pred.threshold * 100));
          const isSelected = pred.pathology === selectedPathology;

          return (
            <button
              key={pred.pathology}
              type="button"
              data-testid={`finding-row-${pred.pathology}`}
              onClick={() => onSelectPathology(pred.pathology)}
              className={cn(
                "w-full rounded-xl border p-3 text-left transition",
                isSelected
                  ? "border-sky-500/70 bg-slate-900/95"
                  : "border-slate-800/90 bg-slate-900/50 hover:border-slate-700",
              )}
            >
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-slate-100">{pred.pathology}</span>
                  {pred.is_positive ? (
                    <span className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-300">
                      <AlertCircle className="h-3 w-3" />
                      Above Threshold ({pred.confidence_tier})
                    </span>
                  ) : pred.confidence_tier === "BORDERLINE" ? (
                    <span className="inline-flex items-center gap-1 rounded-md border border-sky-500/35 bg-sky-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-sky-300">
                      <MinusCircle className="h-3 w-3" />
                      Borderline
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/90 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide text-slate-400">
                      <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                      Below Threshold
                    </span>
                  )}
                </div>

                <div className="font-mono text-xs">
                  <strong
                    className={cn(
                      "text-sm",
                      pred.is_positive ? "text-amber-300" : "text-slate-200",
                    )}
                  >
                    {probPct.toFixed(1)}%
                  </strong>
                  <span className="ml-2 text-[11px] text-slate-400">
                    thr {thrPct.toFixed(1)}% · logit {pred.raw_logit.toFixed(2)}
                  </span>
                </div>
              </div>

              {/* Progress Track + Dashed Operating Threshold Marker */}
              <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  style={{ width: `${probPct}%` }}
                  className={cn(
                    "h-full rounded-full transition-all duration-300",
                    pred.is_positive
                      ? "bg-gradient-to-r from-amber-500 to-orange-400"
                      : pred.confidence_tier === "BORDERLINE"
                        ? "bg-sky-400"
                        : "bg-slate-500",
                  )}
                />
                <div
                  title={`Operating threshold: ${thrPct.toFixed(1)}%`}
                  style={{ left: `${thrPct}%` }}
                  className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_4px_rgba(255,255,255,0.9)]"
                />
              </div>
            </button>
          );
        })}
      </div>

      {/* Compact Recharts Overview */}
      {mounted && (
        <div className="mt-4 border-t border-slate-800/80 pt-3">
          <p className="mb-1 text-[11px] font-medium text-slate-400">
            Comparative Probability Distribution (0–100%, hover for details; white line above marks
            per-class threshold):
          </p>
          <div className="h-40 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 4, right: 18, left: 10, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis
                  type="number"
                  domain={[0, 100]}
                  tick={{ fill: "#94a3b8", fontSize: 10 }}
                  unit="%"
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={110}
                  tick={{ fill: "#cbd5e1", fontSize: 11 }}
                />
                <Tooltip
                  cursor={{ fill: "rgba(30, 41, 59, 0.45)" }}
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "0.75rem",
                    fontSize: "12px",
                    color: "#f1f5f9",
                  }}
                  formatter={(value, _name, props) => {
                    const p = props.payload as (typeof chartData)[number];
                    return [
                      `${value}% (thr ${p.threshPct}%, logit ${p.rawLogit.toFixed(3)}, tier ${p.tier})`,
                      "Probability",
                    ];
                  }}
                />
                <Bar dataKey="probPct" radius={[0, 4, 4, 0]} barSize={14}>
                  {chartData.map((entry) => (
                    <Cell
                      key={entry.name}
                      fill={entry.isPositive ? "#f59e0b" : "#38bdf8"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </section>
  );
}
