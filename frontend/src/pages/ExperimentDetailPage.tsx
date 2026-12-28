import { AlertTriangle, ArrowRight, BarChart3, GitBranch } from "lucide-react";
import { postOp } from "../api/client";
import type { MetricsResponse, PagedRunsResponse, RunSummary, VersionsResponse } from "../api/types";
import { ConfirmLockBanner, SegmentedProgress, StatusBadge } from "../components/Badges";
import type { AutoInterval } from "../hooks/useSnapshot";
import { useSnapshot } from "../hooks/useSnapshot";
import { Link, useRouter } from "../router/router";
import { formatDuration, formatMetricValue, formatRelativeTime, formatUsd } from "../utils/format";
import type { PageTelemetry } from "./DashboardPage";

export function ExperimentDetailPage({
  study,
  autoMs,
  refreshSignal,
  onMeta,
}: {
  study: string;
  autoMs: AutoInterval;
  refreshSignal: number;
  onMeta: (meta: PageTelemetry) => void;
}) {
  const { navigate } = useRouter();
  const snap = useSnapshot<{
    versions: VersionsResponse;
    runs: RunSummary[];
    currentRun: RunSummary | null;
    currentMetrics: MetricsResponse | null;
  }>(
    async (signal) => {
      const [versions, rawRuns] = await Promise.all([
        postOp<VersionsResponse>("versions", { study }, signal),
        postOp<PagedRunsResponse | RunSummary[]>(
          "runs",
          { study, paged: true, limit: 100, offset: 0 },
          signal
        ),
      ]);
      const runs = Array.isArray(rawRuns) ? rawRuns : rawRuns?.runs ?? [];
      const currentRun = runs.find((r) => r.active) ?? runs[0] ?? null;
      let currentMetrics: MetricsResponse | null = null;
      if (currentRun) {
        try {
          currentMetrics = await postOp<MetricsResponse>(
            "metrics",
            { run: currentRun.run, full: false },
            signal
          );
        } catch {
          currentMetrics = null;
        }
      }
      return { versions, runs, currentRun, currentMetrics };
    },
    [study],
    { autoMs, refreshSignal }
  );

  onMeta({ loading: snap.loading, error: snap.error, updatedAt: snap.updatedAt });
  const v = snap.data?.versions;
  const runs = snap.data?.runs ?? [];
  const currentRun = snap.data?.currentRun ?? null;
  const currentMetrics = snap.data?.currentMetrics ?? null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-white">{study}</h1>
          <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-slate-400">
            {v?.follows && (
              <Link
                to={`/experiments/${encodeURIComponent(v.follows.split("@")[0])}`}
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-sky-300 hover:border-sky-500"
              >
                <GitBranch className="h-3 w-3" />
                follows {v.follows}
              </Link>
            )}
            {v?.tags.map((t) => (
              <span key={t} className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
                {t}
              </span>
            ))}
            {v && (
              <span className="tabular-nums">
                Test touches: <strong className="text-slate-200">{v.test_touches.total}</strong>{" "}
                (own {v.test_touches.own}, lineage {v.test_touches.inherited})
              </span>
            )}
          </div>
        </div>
      </div>

      {currentRun && (
        <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                {currentRun.active ? "Current Active Run" : "Latest Run"}
              </span>
              <Link
                to={`/runs/${encodeURIComponent(currentRun.run)}`}
                className="font-mono text-sm font-semibold text-sky-300 hover:underline"
              >
                {currentRun.run}
              </Link>
              <StatusBadge status={currentRun.mode} />
              <StatusBadge status={currentRun.active ? "running" : currentRun.outcome || "done"} />
            </div>
            <div className="flex items-center gap-2 text-xs">
              <Link
                to={`/runs/${encodeURIComponent(currentRun.run)}`}
                className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200 hover:border-sky-500"
              >
                Run Board <ArrowRight className="h-3 w-3" />
              </Link>
              <Link
                to={`/runs/${encodeURIComponent(currentRun.run)}/compare`}
                className="inline-flex items-center gap-1 rounded-md border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-sky-200 hover:bg-sky-500/25"
              >
                <BarChart3 className="h-3.5 w-3.5" />
                Compare Arms &amp; Curves
              </Link>
            </div>
          </div>

          <SegmentedProgress jobs={currentRun.jobs} />
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400 tabular-nums">
            <span>
              {currentRun.jobs.done || 0}/{currentRun.jobs.total || 0} done
              {currentRun.jobs.running ? ` · ${currentRun.jobs.running} running` : ""}
              {currentRun.jobs.waiting ? ` · ${currentRun.jobs.waiting} waiting` : ""}
              {currentRun.jobs.failed ? ` · ${currentRun.jobs.failed} failed` : ""}
            </span>
            <span>
              {formatUsd(currentRun.spent_usd)}
              {currentRun.budget_usd !== null ? ` / ${formatUsd(currentRun.budget_usd)}` : ""}
              {currentRun.burn_rate_usd_hr > 0 ? ` · $${currentRun.burn_rate_usd_hr.toFixed(2)}/h` : ""}
              {currentRun.est_remaining_seconds
                ? ` · ETA ~${formatDuration(currentRun.est_remaining_seconds)}`
                : ""}
            </span>
          </div>

          {currentMetrics?.scores_hidden && <ConfirmLockBanner />}

          {currentMetrics && currentMetrics.by_arm.length > 0 ? (
            <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950/60">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                    <th className="px-3 py-2">Arm</th>
                    <th className="px-3 py-2">Metric</th>
                    <th className="px-3 py-2 text-right">N</th>
                    <th className="px-3 py-2 text-right">Mean</th>
                    <th className="px-3 py-2 text-right">Min</th>
                    <th className="px-3 py-2 text-right">Max</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 tabular-nums">
                  {currentMetrics.by_arm.slice(0, 24).map((row) => {
                    const spec = currentMetrics.specs[row.metric];
                    return (
                      <tr key={`${row.arm}:${row.metric}`} className="hover:bg-slate-800/40">
                        <td className="px-3 py-1.5 font-mono text-slate-200">{row.arm}</td>
                        <td className="px-3 py-1.5 text-slate-300">
                          {spec?.label || row.metric}
                        </td>
                        <td className="px-3 py-1.5 text-right text-slate-400">{row.n}</td>
                        <td className="px-3 py-1.5 text-right font-mono font-medium text-white">
                          {formatMetricValue(row.mean, spec)}
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono text-slate-400">
                          {formatMetricValue(row.min, spec)}
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono text-slate-400">
                          {formatMetricValue(row.max, spec)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-xs text-slate-500">
              {currentMetrics?.scores_hidden
                ? "Claim metrics are sealed while this confirm run is active."
                : "No live or final scalar metrics recorded for this run yet."}
            </div>
          )}
        </section>
      )}

      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
          Immutable Version Lineage
        </h2>
        <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase tracking-wider text-slate-400">
                <th className="px-4 py-2.5">Version</th>
                <th className="px-3 py-2.5">Kind</th>
                <th className="px-3 py-2.5">Status</th>
                <th className="px-3 py-2.5">Changed</th>
                <th className="px-3 py-2.5">Hardware</th>
                <th className="px-3 py-2.5">Reused</th>
                <th className="px-3 py-2.5">Test</th>
                <th className="px-4 py-2.5">Result</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {!v || v.versions.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-6 text-center text-slate-500">
                    No real versions recorded yet (practice runs never bump versions).
                  </td>
                </tr>
              ) : (
                v.versions.map((ver) => (
                  <tr key={ver.version} className="hover:bg-slate-800/40">
                    <td className="px-4 py-2.5 font-mono text-xs font-semibold text-sky-300">
                      {ver.version}
                    </td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={ver.kind} />
                    </td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={ver.status} />
                    </td>
                    <td className="px-3 py-2.5 text-xs text-slate-300">
                      {ver.changed.join(", ") || "initial"}
                    </td>
                    <td className="px-3 py-2.5 text-xs text-slate-300">
                      <div className="flex items-center gap-1.5">
                        <span>{ver.hardware.labels.join(", ") || "—"}</span>
                        {ver.hardware.mixed && (
                          <span title={ver.hardware.warning}>
                            <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-xs text-slate-400 tabular-nums">
                      {ver.reused_jobs > 0 ? `${ver.reused_jobs} (${ver.reused_from.join(", ")})` : "—"}
                    </td>
                    <td className="px-3 py-2.5 text-xs text-slate-300">
                      {ver.touched_test ? "yes" : "no"}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-xs text-slate-200 tabular-nums">
                      {ver.result || "—"}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
          Runs ({runs.length})
        </h2>
        <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase tracking-wider text-slate-400">
                <th className="px-4 py-2.5">Run</th>
                <th className="px-3 py-2.5">Mode</th>
                <th className="px-3 py-2.5">Status</th>
                <th className="px-3 py-2.5 w-44">Progress</th>
                <th className="px-3 py-2.5 text-right">Spent</th>
                <th className="px-3 py-2.5 text-right">Started</th>
                <th className="px-4 py-2.5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {runs.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-6 text-center text-slate-500">
                    No runs for this study yet.
                  </td>
                </tr>
              ) : (
                runs.map((run) => (
                  <tr
                    key={run.run}
                    onClick={() => navigate(`/runs/${encodeURIComponent(run.run)}`)}
                    className="cursor-pointer hover:bg-slate-800/50"
                  >
                    <td className="px-4 py-2.5 font-mono text-xs font-semibold text-sky-300">
                      {run.run}
                    </td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={run.mode} />
                    </td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={run.active ? "running" : run.outcome || "done"} />
                    </td>
                    <td className="px-3 py-2.5">
                      <SegmentedProgress jobs={run.jobs} />
                      <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
                        {run.jobs.done || 0}/{run.jobs.total || 0} done
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-right text-xs text-slate-300 tabular-nums">
                      {formatUsd(run.spent_usd)}
                    </td>
                    <td className="px-3 py-2.5 text-right text-xs text-slate-400 tabular-nums">
                      {formatRelativeTime(run.submitted_at)}
                    </td>
                    <td className="px-4 py-2.5 text-right text-xs">
                      <Link
                        to={`/runs/${encodeURIComponent(run.run)}/compare`}
                        onClick={(e) => e.stopPropagation()}
                        className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-sky-300 hover:border-sky-500"
                      >
                        Compare
                      </Link>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
