import React from "react";
import { Lock } from "lucide-react";

const STATUS_STYLES: Record<string, string> = {
  done: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  running: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  ready: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  waiting: "bg-slate-700/60 text-slate-300 border-slate-600/60",
  requested: "bg-indigo-500/15 text-indigo-300 border-indigo-500/30",
  failed: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  missing: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  cancelled: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  stopped: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  retired: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  released: "bg-slate-800 text-slate-400 border-slate-700",
  frozen: "bg-violet-500/15 text-violet-300 border-violet-500/30",
  pilot: "bg-slate-800 text-slate-300 border-slate-700",
  confirm: "bg-violet-500/15 text-violet-300 border-violet-500/30",
  explore: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  practice: "bg-slate-800 text-slate-300 border-slate-700",
};

export function StatusBadge({ status, className = "" }: { status: string; className?: string }) {
  const style = STATUS_STYLES[status.toLowerCase()] ?? "bg-slate-800 text-slate-300 border-slate-700";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium capitalize ${style} ${className}`}
    >
      {status === "running" && (
        <span className="h-1.5 w-1.5 rounded-full bg-sky-400 animate-pulse" />
      )}
      {status}
    </span>
  );
}

export function SealedChip({ label = "sealed" }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-1 rounded border border-violet-500/40 bg-violet-500/10 px-1.5 py-0.5 text-[11px] font-medium text-violet-300">
      <Lock className="h-3 w-3" />
      {label}
    </span>
  );
}

export function ConfirmLockBanner() {
  return (
    <div
      role="status"
      className="flex items-center gap-3 rounded-lg border border-violet-500/35 bg-violet-950/35 px-4 py-3 text-sm text-violet-200"
    >
      <Lock className="h-4 w-4 shrink-0 text-violet-400" />
      <div>
        <span className="font-semibold">Confirm run active — claim scores are sealed.</span>{" "}
        <span className="text-violet-300/90">
          Operational progress, hardware load, and non-claim training health stay visible; sealed
          metrics and artifacts unlock automatically once every job finishes. The read-only dashboard
          cannot peek.
        </span>
      </div>
    </div>
  );
}

export function SegmentedProgress({ jobs }: { jobs: Record<string, number> }) {
  const total = Math.max(1, jobs.total || 0);
  const done = jobs.done || 0;
  const running = jobs.running || 0;
  const failed = (jobs.failed || 0) + (jobs.missing || 0);
  const cancelled = jobs.cancelled || 0;
  return (
    <div className="flex h-2 w-full overflow-hidden rounded-full bg-slate-800">
      {done > 0 && (
        <div
          className="bg-emerald-500"
          style={{ width: `${(done / total) * 100}%` }}
          title={`Done: ${done}`}
        />
      )}
      {running > 0 && (
        <div
          className="bg-sky-400"
          style={{ width: `${(running / total) * 100}%` }}
          title={`Running: ${running}`}
        />
      )}
      {failed > 0 && (
        <div
          className="bg-rose-500"
          style={{ width: `${(failed / total) * 100}%` }}
          title={`Failed: ${failed}`}
        />
      )}
      {cancelled > 0 && (
        <div
          className="bg-amber-500"
          style={{ width: `${(cancelled / total) * 100}%` }}
          title={`Cancelled: ${cancelled}`}
        />
      )}
    </div>
  );
}

export function MetricCard({
  label,
  value,
  sub,
  accent,
  onClick,
}: {
  label: string;
  value: React.ReactNode;
  sub?: React.ReactNode;
  accent?: "default" | "sky" | "emerald" | "amber" | "rose";
  onClick?: () => void;
}) {
  const ring =
    accent === "rose"
      ? "border-rose-500/35"
      : accent === "amber"
        ? "border-amber-500/35"
        : accent === "sky"
          ? "border-sky-500/30"
          : accent === "emerald"
            ? "border-emerald-500/30"
            : "border-slate-800";
  const Tag = onClick ? "button" : "div";
  return (
    <Tag
      type={onClick ? "button" : undefined}
      onClick={onClick}
      className={`rounded-xl border ${ring} bg-slate-900/80 px-4 py-3 text-left transition ${
        onClick ? "cursor-pointer hover:border-slate-600 hover:bg-slate-900" : ""
      }`}
    >
      <div className="text-xs font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className="mt-1 text-2xl font-semibold text-slate-100 tabular-nums">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-400 tabular-nums">{sub}</div>}
    </Tag>
  );
}
