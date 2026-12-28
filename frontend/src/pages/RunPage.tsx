import { useMemo } from "react";
import { BarChart3, Cpu } from "lucide-react";
import { postOp } from "../api/client";
import type { RunDetail } from "../api/types";
import {
  ConfirmLockBanner,
  MetricCard,
  SegmentedProgress,
  StatusBadge,
} from "../components/Badges";
import { JobsTable } from "../components/JobsTable";
import type { AutoInterval } from "../hooks/useSnapshot";
import { useSnapshot } from "../hooks/useSnapshot";
import { Link, useRouter } from "../router/router";
import { formatDuration, formatUsd } from "../utils/format";
import type { PageTelemetry } from "./DashboardPage";

const PAGE_SIZE = 100;

export function RunPage({
  runId,
  autoMs,
  refreshSignal,
  onMeta,
  onRunLoaded,
}: {
  runId: string;
  autoMs: AutoInterval;
  refreshSignal: number;
  onMeta: (meta: PageTelemetry) => void;
  onRunLoaded?: (study: string) => void;
}) {
  const { params, setQuery } = useRouter();
  const statusFilter = params.get("status") || "";
  const stageFilter = params.get("stage") || "";
  const armFilter = params.get("arm") || "";
  const q = params.get("q") || "";
  const page = Math.max(1, Number(params.get("page") || "1") || 1);

  const snap = useSnapshot<RunDetail>(
    async (signal) => {
      const res = await postOp<RunDetail>("status", { run: runId }, signal);
      onRunLoaded?.(res.study);
      return res;
    },
    [runId],
    { autoMs, refreshSignal }
  );

  onMeta({ loading: snap.loading, error: snap.error, updatedAt: snap.updatedAt });
  const run = snap.data;

  const stages = useMemo(
    () => Array.from(new Set((run?.job_list ?? []).map((j) => j.stage))).sort(),
    [run]
  );
  const arms = useMemo(
    () => Array.from(new Set((run?.job_list ?? []).map((j) => j.arm).filter(Boolean) as string[])).sort(),
    [run]
  );

  const filteredJobs = useMemo(() => {
    const all = run?.job_list ?? [];
    const needle = q.trim().toLowerCase();
    return all.filter((j) => {
      if (statusFilter && j.status !== statusFilter) return false;
      if (stageFilter && j.stage !== stageFilter) return false;
      if (armFilter && (j.arm || "") !== armFilter) return false;
      if (
        needle &&
        !j.key.toLowerCase().includes(needle) &&
        !(j.arm || "").toLowerCase().includes(needle) &&
        !String(j.seed).includes(needle)
      ) {
        return false;
      }
      return true;
    });
  }, [run, statusFilter, stageFilter, armFilter, q]);

  const pageSlice = filteredJobs.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

  const startupSummary = useMemo(() => {
    const measured = (run?.machines ?? []).filter(
      (m) => !m.local && (m.boot_seconds !== null || m.prepare_seconds !== null)
    );
    if (!measured.length) return null;
    const boot = Math.max(...measured.map((m) => m.boot_seconds ?? 0));
    const prep = Math.max(...measured.map((m) => m.prepare_seconds ?? 0));
    return { boot, prep, total: boot + prep };
  }, [run]);

  if (!run) {
    return (
      <div className="py-16 text-center text-sm text-slate-400">
        {snap.loading ? `Loading run ${runId}…` : "Run not found."}
      </div>
    );
  }

  const liveMachines = run.machines.filter((m) => m.status !== "released");

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="font-mono text-xl font-semibold text-white">{run.run}</h1>
            <StatusBadge status={run.mode} />
            <StatusBadge status={run.active ? "running" : run.outcome || "done"} />
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-400">
            <Link
              to={`/experiments/${encodeURIComponent(run.study)}`}
              className="text-sky-300 hover:underline"
            >
              {run.study}
            </Link>
            <span>·</span>
            <span className="tabular-nums">
              Elapsed {formatDuration(((run.finished_at ?? Date.now() / 1000) - run.submitted_at))}
            </span>
            {startupSummary && (
              <>
                <span>·</span>
                <span className="tabular-nums">
                  Startup: boot {Math.round(startupSummary.boot)}s · install{" "}
                  {Math.round(startupSummary.prep)}s
                </span>
              </>
            )}
          </div>
          {run.reason && <p className="mt-1 text-xs text-amber-300">Reason: {run.reason}</p>}
        </div>

        <Link
          to={`/runs/${encodeURIComponent(run.run)}/compare`}
          className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/25"
        >
          <BarChart3 className="h-4 w-4" />
          Compare Arms &amp; Curves
        </Link>
      </div>

      {run.scores_hidden && <ConfirmLockBanner />}

      <section className="space-y-3">
        <SegmentedProgress jobs={run.jobs} />
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricCard
            label="Progress"
            value={`${run.jobs.done || 0} / ${run.jobs.total || 0}`}
            sub={`${run.jobs.running || 0} running · ${run.jobs.waiting || 0} waiting${
              run.reused ? ` · ${run.reused} reused` : ""
            }`}
          />
          <MetricCard
            label="Spend"
            value={formatUsd(run.spent_usd)}
            sub={
              run.budget_usd !== null
                ? `of ${formatUsd(run.budget_usd)} cap`
                : "Local / no cap"
            }
          />
          <MetricCard
            label="Burn / ETA"
            value={run.burn_rate_usd_hr > 0 ? `$${run.burn_rate_usd_hr.toFixed(2)}/h` : "$0.00/h"}
            sub={
              run.est_remaining_seconds
                ? `ETA ~${formatDuration(run.est_remaining_seconds)}${
                    run.est_remaining_usd ? ` (~${formatUsd(run.est_remaining_usd)})` : ""
                  }`
                : run.active
                  ? "Estimating…"
                  : "Finished"
            }
          />
          <MetricCard
            label="Failures"
            value={(run.jobs.failed || 0) + (run.jobs.missing || 0)}
            accent={(run.jobs.failed || 0) + (run.jobs.missing || 0) > 0 ? "rose" : "default"}
            onClick={() => setQuery({ status: statusFilter === "failed" ? null : "failed", page: null })}
          />
        </div>
      </section>

      {liveMachines.length > 0 && (
        <section className="space-y-2">
          <h2 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Cpu className="h-3.5 w-3.5" />
            Active Machines ({liveMachines.length})
          </h2>
          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {liveMachines.map((m) => (
              <div
                key={m.name}
                className="rounded-xl border border-slate-800 bg-slate-900/80 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-mono font-medium text-slate-100">{m.name}</span>
                  <StatusBadge status={m.status} />
                </div>
                <div className="mt-1.5 flex items-center justify-between text-slate-400 tabular-nums">
                  <span>
                    {m.gpus > 0
                      ? `${m.gpus} × ${m.gpu_model || "GPU"}${m.vram_gb ? ` ${Math.round(m.vram_gb)}G` : ""}`
                      : m.local
                        ? "Local CPU"
                        : "CPU"}
                  </span>
                  <span>${m.hourly_usd.toFixed(2)}/h</span>
                </div>
                {m.live && (
                  <div className="mt-2 space-y-1.5">
                    {m.live.gpu_percent !== undefined && (
                      <div>
                        <div className="flex justify-between text-[11px] text-slate-400 tabular-nums">
                          <span>GPU</span>
                          <span>{Math.round(m.live.gpu_percent)}%</span>
                        </div>
                        <div className="mt-0.5 h-1.5 overflow-hidden rounded-full bg-slate-800">
                          <div
                            className="h-full bg-sky-400"
                            style={{ width: `${Math.min(100, m.live.gpu_percent)}%` }}
                          />
                        </div>
                      </div>
                    )}
                    <div className="text-[11px] text-slate-400 tabular-nums">
                      {[
                        m.live.vram_gb !== undefined
                          ? `VRAM ${m.live.vram_gb.toFixed(1)}/${Math.round(m.live.vram_total_gb ?? m.vram_gb ?? 0)}G`
                          : "",
                        m.live.cpu_percent !== undefined ? `CPU ${Math.round(m.live.cpu_percent)}%` : "",
                        m.live.running ? `${m.live.running} jobs` : "",
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
            Jobs ({filteredJobs.length}
            {filteredJobs.length !== run.job_list.length ? ` of ${run.job_list.length}` : ""})
          </h2>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <input
              type="text"
              value={q}
              onChange={(e) => setQuery({ q: e.target.value, page: null })}
              placeholder="Search key, arm, seed..."
              className="w-48 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
            />
            <select
              aria-label="Filter stage"
              value={stageFilter}
              onChange={(e) => setQuery({ stage: e.target.value || null, page: null })}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200"
            >
              <option value="">All stages</option>
              {stages.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
            {arms.length > 0 && (
              <select
                aria-label="Filter arm"
                value={armFilter}
                onChange={(e) => setQuery({ arm: e.target.value || null, page: null })}
                className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200"
              >
                <option value="">All arms</option>
                {arms.map((a) => (
                  <option key={a} value={a}>
                    {a}
                  </option>
                ))}
              </select>
            )}
            <select
              aria-label="Filter status"
              value={statusFilter}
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
          </div>
        </div>

        <JobsTable
          jobs={pageSlice.map((j) => ({ ...j, scores_hidden: run.scores_hidden }))}
          defaultRunId={run.run}
          specs={run.metrics ?? {}}
          total={filteredJobs.length}
          page={page}
          pageSize={PAGE_SIZE}
          onPageChange={(next) => setQuery({ page: String(next) })}
        />
      </section>
    </div>
  );
}
