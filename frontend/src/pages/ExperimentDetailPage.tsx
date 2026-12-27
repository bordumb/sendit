import { AlertTriangle, GitBranch } from "lucide-react";
import { postOp } from "../api/client";
import type { PagedRunsResponse, VersionsResponse } from "../api/types";
import { SegmentedProgress, StatusBadge } from "../components/Badges";
import type { AutoInterval } from "../hooks/useSnapshot";
import { useSnapshot } from "../hooks/useSnapshot";
import { Link, useRouter } from "../router/router";
import { formatRelativeTime, formatUsd } from "../utils/format";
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
  const snap = useSnapshot<{ versions: VersionsResponse; runs: PagedRunsResponse }>(
    async (signal) => {
      const [versions, runs] = await Promise.all([
        postOp<VersionsResponse>("versions", { study }, signal),
        postOp<PagedRunsResponse>("runs", { study, paged: true, limit: 100, offset: 0 }, signal),
      ]);
      return { versions, runs };
    },
    [study],
    { autoMs, refreshSignal }
  );

  onMeta({ loading: snap.loading, error: snap.error, updatedAt: snap.updatedAt });
  const v = snap.data?.versions;
  const runs = snap.data?.runs.runs ?? [];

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
                <th className="px-4 py-2.5 text-right">Started</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {runs.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-center text-slate-500">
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
                    <td className="px-4 py-2.5 text-right text-xs text-slate-400 tabular-nums">
                      {formatRelativeTime(run.submitted_at)}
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
