import { AlertTriangle, ArrowRight, BarChart3, Terminal } from "lucide-react";
import { postOp } from "../api/client";
import type { OverviewResponse } from "../api/types";
import { MetricCard, SegmentedProgress, StatusBadge } from "../components/Badges";
import { JobsTable } from "../components/JobsTable";
import type { AutoInterval } from "../hooks/useSnapshot";
import { useSnapshot } from "../hooks/useSnapshot";
import { Link, useRouter } from "../router/router";
import { formatDuration, formatUsd } from "../utils/format";

export interface PageTelemetry {
  loading: boolean;
  error: string | null;
  updatedAt: number | null;
  runningCount?: number;
}

const PAGE_SIZE = 50;

export function DashboardPage({
  autoMs,
  refreshSignal,
  onMeta,
}: {
  autoMs: AutoInterval;
  refreshSignal: number;
  onMeta: (meta: PageTelemetry) => void;
}) {
  const { params, setQuery } = useRouter();
  const status = params.get("status") || "";
  const stage = params.get("stage") || "";
  const study = params.get("study") || "";
  const q = params.get("q") || "";
  const alertsOnly = params.get("alerts") === "1";
  const page = Math.max(1, Number(params.get("page") || "1") || 1);

  const snap = useSnapshot<OverviewResponse>(
    (signal) =>
      postOp<OverviewResponse>(
        "overview",
        {
          status: status || undefined,
          stage: stage || undefined,
          study: study || undefined,
          q: q || undefined,
          alerts_only: alertsOnly,
          limit: PAGE_SIZE,
          offset: (page - 1) * PAGE_SIZE,
        },
        signal
      ),
    [status, stage, study, q, alertsOnly, page],
    { autoMs, refreshSignal }
  );

  onMeta({
    loading: snap.loading,
    error: snap.error,
    updatedAt: snap.updatedAt,
    runningCount: snap.data?.kpis.running_jobs,
  });

  const data = snap.data;
  const isEmpty = data && data.kpis.total_runs === 0 && data.jobs.total === 0;

  if (isEmpty) {
    return (
      <div className="mx-auto mt-10 max-w-2xl rounded-2xl border border-slate-800 bg-slate-900/70 p-8 text-center">
        <Terminal className="mx-auto h-10 w-10 text-sky-400" />
        <h1 className="mt-4 text-xl font-semibold text-white">No experiments or runs yet</h1>
        <p className="mt-2 text-sm text-slate-400">
          Create your first numbered study and run a local practice pass, then click{" "}
          <span className="font-medium text-slate-200">Refresh</span> (or press{" "}
          <kbd className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-xs">R</kbd>
          ).
        </p>
        <div className="mt-5 space-y-2 rounded-xl border border-slate-800 bg-slate-950 p-4 text-left font-mono text-xs text-sky-300">
          <div>uv run sendit new my-experiment</div>
          <div>cd experiments/00001_my-experiment &amp;&amp; uv run sendit run --practice</div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {data && (
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
          <MetricCard
            label="Active Runs"
            value={data.kpis.active_runs}
            sub={`${data.kpis.total_runs} total recorded`}
            accent={data.kpis.active_runs > 0 ? "sky" : "default"}
          />
          <MetricCard
            label="Jobs Running"
            value={data.kpis.running_jobs}
            sub={`${data.kpis.waiting_jobs} waiting · ${data.kpis.done_jobs} done`}
            accent={data.kpis.running_jobs > 0 ? "sky" : "default"}
            onClick={() => setQuery({ status: status === "running" ? null : "running", page: null })}
          />
          <MetricCard
            label="Live Burn Rate"
            value={data.kpis.burn_rate_usd_hr > 0 ? `$${data.kpis.burn_rate_usd_hr.toFixed(2)}/h` : "$0.00/h"}
            sub={
              data.kpis.active_gpus > 0
                ? `${data.kpis.active_gpus} GPU${data.kpis.active_gpus === 1 ? "" : "s"}${
                    data.kpis.avg_gpu_percent !== null ? ` · avg ${data.kpis.avg_gpu_percent}%` : ""
                  }`
                : "No paid GPUs active"
            }
          />
          <MetricCard
            label="Failed Jobs"
            value={data.kpis.failed_jobs}
            sub="Click to filter failures"
            accent={data.kpis.failed_jobs > 0 ? "rose" : "default"}
            onClick={() => setQuery({ status: status === "failed" ? null : "failed", page: null })}
          />
          <MetricCard
            label="Health Alerts"
            value={data.kpis.alerts_count}
            sub="NaNs, warnings, stalls, failures"
            accent={data.kpis.alerts_count > 0 ? "amber" : "emerald"}
            onClick={() => setQuery({ alerts: alertsOnly ? null : "1", page: null })}
          />
        </section>
      )}

      {data && data.active_runs.length > 0 && (
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
              Active Runs ({data.active_runs.length})
            </h2>
          </div>
          <div className="grid gap-3 lg:grid-cols-2">
            {data.active_runs.map((run) => (
              <div
                key={run.run}
                className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 transition hover:border-slate-700"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <Link
                      to={`/runs/${encodeURIComponent(run.run)}`}
                      className="font-mono text-sm font-semibold text-sky-300 hover:underline"
                    >
                      {run.run}
                    </Link>
                    <span className="mx-2 text-slate-600">·</span>
                    <Link
                      to={`/experiments/${encodeURIComponent(run.study)}`}
                      className="text-sm text-slate-200 hover:underline"
                    >
                      {run.study}
                    </Link>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <StatusBadge status={run.mode} />
                    <StatusBadge status="running" />
                  </div>
                </div>

                <div className="mt-3">
                  <SegmentedProgress jobs={run.jobs} />
                </div>

                <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400 tabular-nums">
                  <span>
                    {run.jobs.done || 0}/{run.jobs.total || 0} done · {run.jobs.running || 0} running
                    {run.jobs.failed ? ` · ${run.jobs.failed} failed` : ""}
                  </span>
                  <span>
                    {formatUsd(run.spent_usd)}
                    {run.budget_usd !== null ? ` / ${formatUsd(run.budget_usd)}` : ""}
                    {run.burn_rate_usd_hr > 0 ? ` · $${run.burn_rate_usd_hr.toFixed(2)}/h` : ""}
                    {run.est_remaining_seconds ? ` · ETA ~${formatDuration(run.est_remaining_seconds)}` : ""}
                  </span>
                </div>

                <div className="mt-3 flex items-center gap-2 text-xs">
                  <Link
                    to={`/runs/${encodeURIComponent(run.run)}`}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200 hover:border-sky-500 hover:text-sky-200"
                  >
                    Run Board
                    <ArrowRight className="h-3 w-3" />
                  </Link>
                  <Link
                    to={`/runs/${encodeURIComponent(run.run)}/compare`}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200 hover:border-sky-500 hover:text-sky-200"
                  >
                    <BarChart3 className="h-3 w-3" />
                    Compare Arms
                  </Link>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {data && data.alerts.length > 0 && (
        <section className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-4">
          <div className="mb-2 flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-300">
              <AlertTriangle className="h-4 w-4" />
              Recent Health Alerts ({data.alerts.length})
            </div>
            <button
              type="button"
              onClick={() => setQuery({ alerts: alertsOnly ? null : "1", page: null })}
              className="text-xs text-amber-300 underline hover:text-amber-200"
            >
              {alertsOnly ? "Show all jobs" : "Filter jobs to alerts"}
            </button>
          </div>
          <div className="grid gap-1.5 sm:grid-cols-2">
            {data.alerts.slice(0, 6).map((alert, idx) => (
              <Link
                key={`${alert.run}-${alert.job}-${idx}`}
                to={`/runs/${encodeURIComponent(alert.run)}/jobs/${encodeURIComponent(alert.job)}`}
                className="flex items-center justify-between gap-2 rounded-lg border border-amber-500/20 bg-slate-950/60 px-3 py-1.5 text-xs hover:border-amber-400/50"
              >
                <span className="truncate font-mono text-slate-200">{alert.job}</span>
                <span className="truncate text-amber-300">{alert.message}</span>
              </Link>
            ))}
          </div>
        </section>
      )}

      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
            All Jobs {data ? `(${data.jobs.total})` : ""}
          </h2>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <input
              type="text"
              value={q}
              onChange={(e) => setQuery({ q: e.target.value, page: null })}
              placeholder="Search job, arm, study, run..."
              className="w-56 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
            />
            <select
              aria-label="Filter by status"
              value={status}
              onChange={(e) => setQuery({ status: e.target.value || null, page: null })}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200"
            >
              <option value="">All statuses</option>
              <option value="running">Running</option>
              <option value="failed">Failed</option>
              <option value="waiting">Waiting</option>
              <option value="done">Done</option>
              <option value="cancelled">Cancelled</option>
            </select>
            <input
              type="text"
              value={stage}
              onChange={(e) => setQuery({ stage: e.target.value, page: null })}
              placeholder="Stage..."
              className="w-28 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
            />
            {(status || stage || study || q || alertsOnly) && (
              <button
                type="button"
                onClick={() => setQuery({ status: null, stage: null, study: null, q: null, alerts: null, page: null })}
                className="rounded-md border border-slate-700 px-2.5 py-1.5 text-slate-300 hover:bg-slate-800"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        <JobsTable
          jobs={data?.jobs.items ?? []}
          showRunColumn
          total={data?.jobs.total ?? 0}
          page={page}
          pageSize={PAGE_SIZE}
          onPageChange={(next) => setQuery({ page: String(next) })}
        />
      </section>
    </div>
  );
}
