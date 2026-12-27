import { AlertTriangle, ChevronLeft, ChevronRight, Tag } from "lucide-react";
import { postOp } from "../api/client";
import type { CatalogResponse } from "../api/types";
import { StatusBadge } from "../components/Badges";
import type { AutoInterval } from "../hooks/useSnapshot";
import { useSnapshot } from "../hooks/useSnapshot";
import { Link, useRouter } from "../router/router";
import type { PageTelemetry } from "./DashboardPage";

const PAGE_SIZE = 50;

export function ExperimentsPage({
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
  const tag = params.get("tag") || "";
  const status = params.get("status") || "";
  const page = Math.max(1, Number(params.get("page") || "1") || 1);

  const snap = useSnapshot<CatalogResponse>(
    (signal) =>
      postOp<CatalogResponse>(
        "list",
        {
          q: q || undefined,
          tag: tag || undefined,
          status: status || undefined,
          limit: PAGE_SIZE,
          offset: (page - 1) * PAGE_SIZE,
        },
        signal
      ),
    [q, tag, status, page],
    { autoMs, refreshSignal }
  );

  onMeta({ loading: snap.loading, error: snap.error, updatedAt: snap.updatedAt });
  const data = snap.data;
  const totalPages = Math.max(1, Math.ceil((data?.total ?? 0) / PAGE_SIZE));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-white">Experiments Catalog</h1>
          <p className="text-xs text-slate-400">
            {data ? `${data.total} numbered experiment${data.total === 1 ? "" : "s"}` : "Loading…"}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            type="text"
            value={q}
            onChange={(e) => setQuery({ q: e.target.value, page: null })}
            placeholder="Search experiments or tags..."
            className="w-60 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
          />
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
            <option value="practice">Practice</option>
            <option value="new">New</option>
          </select>
        </div>
      </div>

      {data && data.all_tags.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <Tag className="h-3.5 w-3.5 text-slate-500" />
          {data.all_tags.map((t) => {
            const active = tag.toLowerCase() === t.toLowerCase();
            return (
              <button
                key={t}
                type="button"
                onClick={() => setQuery({ tag: active ? null : t, page: null })}
                className={`rounded-full border px-2.5 py-0.5 text-xs transition ${
                  active
                    ? "border-sky-500 bg-sky-500/20 text-sky-200"
                    : "border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-100"
                }`}
              >
                {t}
              </button>
            );
          })}
        </div>
      )}

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase tracking-wider text-slate-400">
                <th className="px-4 py-2.5">#</th>
                <th className="px-4 py-2.5">Name</th>
                <th className="px-3 py-2.5">Version</th>
                <th className="px-3 py-2.5">Kind</th>
                <th className="px-3 py-2.5">Status</th>
                <th className="px-3 py-2.5 text-right">Test Touches</th>
                <th className="px-3 py-2.5">Result</th>
                <th className="px-3 py-2.5 text-right">Runs</th>
                <th className="px-4 py-2.5">Tags / Follows</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {!data || data.items.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-4 py-8 text-center text-slate-500">
                    {snap.loading ? "Loading experiments…" : "No experiments found."}
                  </td>
                </tr>
              ) : (
                data.items.map((item) => (
                  <tr
                    key={item.study}
                    onClick={() => navigate(`/experiments/${encodeURIComponent(item.study)}`)}
                    className="cursor-pointer transition hover:bg-slate-800/50"
                  >
                    <td className="px-4 py-2.5 font-mono text-xs text-slate-400 tabular-nums">
                      {item.number}
                    </td>
                    <td className="px-4 py-2.5">
                      <div className="flex items-center gap-1.5 font-medium text-sky-300">
                        <span>{item.name}</span>
                        {item.hardware_mixed && (
                          <span title="Mixed hardware/CUDA stack in latest version">
                            <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-xs text-slate-200">{item.version}</td>
                    <td className="px-3 py-2.5">
                      {item.kind !== "-" ? <StatusBadge status={item.kind} /> : <span className="text-slate-600">—</span>}
                    </td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={item.status} />
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-xs text-slate-300 tabular-nums">
                      {item.test_touches.total}
                      {item.test_touches.inherited > 0
                        ? ` (${item.test_touches.own}+${item.test_touches.inherited})`
                        : ""}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-xs text-slate-300 tabular-nums">
                      {item.result || "—"}
                    </td>
                    <td className="px-3 py-2.5 text-right text-xs text-slate-300 tabular-nums">
                      {item.total_runs}
                    </td>
                    <td className="px-4 py-2.5 text-xs text-slate-400">
                      <div className="flex flex-wrap items-center gap-1">
                        {item.tags.map((t) => (
                          <span
                            key={t}
                            className="rounded bg-slate-800 px-1.5 py-0.5 text-[11px] text-slate-300"
                          >
                            {t}
                          </span>
                        ))}
                        {item.follows && (
                          <Link
                            to={`/experiments/${encodeURIComponent(item.follows.split("@")[0])}`}
                            onClick={(e) => e.stopPropagation()}
                            className="font-mono text-[11px] text-sky-400 hover:underline"
                          >
                            ← {item.follows}
                          </Link>
                        )}
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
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
