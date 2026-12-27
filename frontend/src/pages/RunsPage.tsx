import { ChevronLeft, ChevronRight } from "lucide-react";
import { postOp } from "../api/client";
import type { PagedRunsResponse } from "../api/types";
import { SegmentedProgress, StatusBadge } from "../components/Badges";
import type { AutoInterval } from "../hooks/useSnapshot";
import { useSnapshot } from "../hooks/useSnapshot";
import { useRouter } from "../router/router";
import { formatRelativeTime, formatUsd } from "../utils/format";
import type { PageTelemetry } from "./DashboardPage";

const PAGE_SIZE = 50;

export function RunsPage({
  autoMs,
  refreshSignal,
  onMeta,
}: {
  autoMs: AutoInterval;
  refreshSignal: number;
  onMeta: (meta: PageTelemetry) => void;
}) {
  const { params, setQuery, navigate } = useRouter();
  const q = params.get("q") || "";
  const mode = params.get("mode") || "";
  const status = params.get("status") || "";
  const page = Math.max(1, Number(params.get("page") || "1") || 1);

  const snap = useSnapshot<PagedRunsResponse>(
    async (signal) => {
      const raw = await postOp<PagedRunsResponse | PagedRunsResponse["runs"]>(
        "runs",
        {
          paged: true,
          q: q || undefined,
          mode: mode || undefined,
          status: status || undefined,
          limit: PAGE_SIZE,
          offset: (page - 1) * PAGE_SIZE,
        },
        signal
      );
      if (Array.isArray(raw)) {
        return { runs: raw, total: raw.length, limit: PAGE_SIZE, offset: 0 };
      }
      return {
        runs: raw?.runs ?? [],
        total: raw?.total ?? 0,
        limit: raw?.limit ?? PAGE_SIZE,
        offset: raw?.offset ?? 0,
      };
    },
    [q, mode, status, page],
    { autoMs, refreshSignal }
  );

  onMeta({ loading: snap.loading, error: snap.error, updatedAt: snap.updatedAt });
  const data = snap.data;
  const totalPages = Math.max(1, Math.ceil((data?.total ?? 0) / PAGE_SIZE));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-white">Runs</h1>
          <p className="text-xs text-slate-400">
            {data ? `${data.total} total run${data.total === 1 ? "" : "s"}` : "Loading…"}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            type="text"
            value={q}
            onChange={(e) => setQuery({ q: e.target.value, page: null })}
            placeholder="Search run ID or study..."
            className="w-56 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
          />
          <select
            aria-label="Filter by mode"
            value={mode}
            onChange={(e) => setQuery({ mode: e.target.value || null, page: null })}
            className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200"
          >
            <option value="">All modes</option>
            <option value="confirm">Confirm</option>
            <option value="explore">Explore</option>
            <option value="practice">Practice</option>
          </select>
          <select
            aria-label="Filter by status"
            value={status}
            onChange={(e) => setQuery({ status: e.target.value || null, page: null })}
            className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200"
          >
            <option value="">All statuses</option>
            <option value="running">Running</option>
            <option value="done">Done</option>
            <option value="failed">Failed</option>
            <option value="stopped">Stopped</option>
          </select>
        </div>
      </div>

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase tracking-wider text-slate-400">
              <th className="px-4 py-2.5">Run</th>
              <th className="px-4 py-2.5">Study</th>
              <th className="px-3 py-2.5">Mode</th>
              <th className="px-3 py-2.5">Status</th>
              <th className="px-3 py-2.5 w-44">Jobs</th>
              <th className="px-3 py-2.5 text-right">Spent</th>
              <th className="px-4 py-2.5 text-right">Started</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {!data || data.runs.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                  {snap.loading ? "Loading runs…" : "No runs match."}
                </td>
              </tr>
            ) : (
              data.runs.map((run) => (
                <tr
                  key={run.run}
                  onClick={() => navigate(`/runs/${encodeURIComponent(run.run)}`)}
                  className="cursor-pointer hover:bg-slate-800/50"
                >
                  <td className="px-4 py-2.5 font-mono text-xs font-semibold text-sky-300">
                    {run.run}
                  </td>
                  <td className="px-4 py-2.5 text-slate-200">{run.study}</td>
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
        {totalPages > 1 && (
          <div className="flex items-center justify-between border-t border-slate-800 bg-slate-950/50 px-4 py-2 text-xs text-slate-400">
            <span>
              Page {page} of {totalPages}
            </span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setQuery({ page: String(page - 1) })}
                className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-slate-200 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => setQuery({ page: String(page + 1) })}
                className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-slate-200 disabled:opacity-40"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
