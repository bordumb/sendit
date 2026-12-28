import { AlertTriangle, ChevronLeft, ChevronRight, Lock } from "lucide-react";
import type { JobItem, MetricSpec } from "../api/types";
import { useRouter } from "../router/router";
import { formatDuration, formatMetricValue } from "../utils/format";
import { SealedChip, StatusBadge } from "./Badges";

export interface JobRowItem extends JobItem {
  run?: string;
  study?: string;
  scores_hidden?: boolean;
}

function summarizeJobDetail(job: JobRowItem, specs: Record<string, MetricSpec>): string {
  const parts: string[] = [];
  if (job.failure && job.status !== "done") {
    const first = (job.failure.message || job.failure.reason || "").trim().split("\n")[0];
    if (first) parts.push(first.slice(0, 100));
  } else if (job.status === "running" && job.live) {
    const p = job.live.progress;
    if (p?.step !== undefined && p?.step !== null && p?.total) {
      const pct = Math.min(100, Math.round((p.step / p.total) * 100));
      parts.push(`${p.phase ? `${p.phase} ` : ""}${p.step}/${p.total} (${pct}%)`);
    } else if (p?.step !== undefined && p?.step !== null) {
      parts.push(`${p.phase ? `${p.phase} ` : "step "}${p.step}`);
    }
    const latest = job.live.latest ?? {};
    const keys = Object.keys(latest);
    const headlines = keys.filter((k) => specs[k]?.headline);
    const chosen = (headlines.length ? headlines : keys).slice(0, 2);
    for (const k of chosen) {
      const label = specs[k]?.label || k;
      const trend = job.live.summary?.[k]?.trend;
      const arrow = trend === "up" ? "↑" : trend === "down" ? "↓" : "";
      const warn = job.live.warnings?.[k] ? "⚠" : "";
      parts.push(`${label} ${formatMetricValue(latest[k], specs[k])}${arrow}${warn}`);
    }
    if (job.live.stalled_seconds) {
      parts.push(`stalled? (${formatDuration(job.live.stalled_seconds)})`);
    } else if (p?.eta_seconds) {
      parts.push(`ETA ${formatDuration(p.eta_seconds)}`);
    }
  } else if (job.values && Object.keys(job.values).length > 0) {
    const keys = Object.keys(job.values);
    const headlines = keys.filter((k) => specs[k]?.headline);
    const chosen = (headlines.length ? headlines : keys).slice(0, 3);
    parts.push(
      chosen
        .map((k) => `${specs[k]?.label || k}=${formatMetricValue(job.values[k], specs[k])}`)
        .join("  ")
    );
  } else if (job.checkpoint_step) {
    parts.push(`ckpt step ${job.checkpoint_step}`);
  }
  if (job.non_finite_logged && Object.keys(job.non_finite_logged).length > 0) {
    const n = Object.values(job.non_finite_logged).reduce((a, b) => a + b, 0);
    parts.push(`${n} NaN`);
  }
  return parts.join(" · ") || "—";
}

export function JobsTable({
  jobs,
  defaultRunId,
  showRunColumn = false,
  specs = {},
  total,
  page = 1,
  pageSize = 50,
  onPageChange,
}: {
  jobs: JobRowItem[];
  defaultRunId?: string;
  showRunColumn?: boolean;
  specs?: Record<string, MetricSpec>;
  total?: number;
  page?: number;
  pageSize?: number;
  onPageChange?: (nextPage: number) => void;
}) {
  const { navigate } = useRouter();
  const totalCount = total ?? jobs.length;
  const totalPages = Math.max(1, Math.ceil(totalCount / pageSize));

  return (
    <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-800 bg-slate-950/60 text-xs font-medium uppercase tracking-wider text-slate-400">
              {showRunColumn && <th className="px-4 py-2.5">Run / Study</th>}
              <th className="px-4 py-2.5">Job</th>
              <th className="px-3 py-2.5">Stage</th>
              <th className="px-3 py-2.5">Status</th>
              <th className="px-3 py-2.5">Time</th>
              <th className="px-3 py-2.5">Node</th>
              <th className="px-4 py-2.5">Detail</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {jobs.length === 0 ? (
              <tr>
                <td
                  colSpan={showRunColumn ? 7 : 6}
                  className="px-4 py-8 text-center text-slate-500"
                >
                  No jobs match the current filters.
                </td>
              </tr>
            ) : (
              jobs.map((job) => {
                const runId = job.run || defaultRunId || "";
                const elapsed =
                  job.started_at !== null
                    ? formatDuration(((job.ended_at ?? Date.now() / 1000) - job.started_at))
                    : job.reused
                      ? "reused"
                      : "—";
                const hasWarn =
                  Boolean(job.live?.stalled_seconds) ||
                  Boolean(job.live?.warnings && Object.keys(job.live.warnings).length) ||
                  Boolean(job.non_finite_logged && Object.keys(job.non_finite_logged).length);
                return (
                  <tr
                    key={`${runId}:${job.id}`}
                    onClick={() =>
                      runId &&
                      navigate(`/runs/${encodeURIComponent(runId)}/jobs/${encodeURIComponent(job.key)}`)
                    }
                    className="cursor-pointer transition hover:bg-slate-800/55"
                  >
                    {showRunColumn && (
                      <td className="px-4 py-2.5 align-top">
                        <div className="font-mono text-xs text-sky-300">{runId}</div>
                        <div className="max-w-[180px] truncate text-xs text-slate-400">
                          {job.study}
                        </div>
                      </td>
                    )}
                    <td className="px-4 py-2.5 align-top">
                      <div className="flex items-center gap-1.5 font-mono text-xs font-medium text-slate-100">
                        <span className="max-w-[260px] truncate" title={job.key}>
                          {job.key}
                        </span>
                        {hasWarn && <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />}
                        {job.scores_hidden && <Lock className="h-3 w-3 shrink-0 text-violet-400" />}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-500 tabular-nums">
                        {job.arm ? `arm ${job.arm} · ` : ""}seed {job.seed}
                        {job.attempt > 1 ? ` · try ${job.attempt}` : ""}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 align-top text-xs text-slate-300">{job.stage}</td>
                    <td className="px-3 py-2.5 align-top">
                      <StatusBadge status={job.status} />
                    </td>
                    <td className="px-3 py-2.5 align-top text-xs text-slate-300 tabular-nums">
                      {elapsed}
                    </td>
                    <td className="px-3 py-2.5 align-top font-mono text-xs text-slate-400">
                      {job.nodes.length ? job.nodes.join(", ") : "—"}
                    </td>
                    <td className="px-4 py-2.5 align-top text-xs text-slate-300 tabular-nums">
                      <div className="flex flex-wrap items-center gap-2">
                        <span>{summarizeJobDetail(job, specs)}</span>
                        {job.scores_hidden && Object.keys(job.values).length === 0 && job.status === "done" && (
                          <SealedChip />
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
      {onPageChange && totalPages > 1 && (
        <div className="flex items-center justify-between border-t border-slate-800 bg-slate-950/50 px-4 py-2 text-xs text-slate-400 tabular-nums">
          <span>
            Showing {(page - 1) * pageSize + 1}–{Math.min(page * pageSize, totalCount)} of{" "}
            {totalCount}
          </span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => onPageChange(page - 1)}
              className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-slate-200 hover:bg-slate-800 disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <span className="px-2">
              {page} / {totalPages}
            </span>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => onPageChange(page + 1)}
              className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-slate-200 hover:bg-slate-800 disabled:opacity-40"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
