import { AlertTriangle, ArrowLeft, ArrowRight, Cpu, FileText, LineChart, Terminal } from "lucide-react";
import { postOp } from "../api/client";
import type { JobDetailResponse } from "../api/types";
import { ArtifactViewer } from "../components/ArtifactViewer";
import { ConfirmLockBanner, SealedChip, StatusBadge } from "../components/Badges";
import { LogViewer } from "../components/LogViewer";
import { Sparkline } from "../components/Sparkline";
import { SERIES_COLORS, TimeSeriesChart } from "../components/TimeSeriesChart";
import type { AutoInterval } from "../hooks/useSnapshot";
import { useSnapshot } from "../hooks/useSnapshot";
import { Link, useRouter } from "../router/router";
import { formatDuration, formatMetricValue } from "../utils/format";
import type { PageTelemetry } from "./DashboardPage";

type JobTab = "overview" | "artifacts" | "logs" | "hardware";

export function JobDetailPage({
  runId,
  jobKey,
  autoMs,
  refreshSignal,
  onMeta,
  onRunLoaded,
}: {
  runId: string;
  jobKey: string;
  autoMs: AutoInterval;
  refreshSignal: number;
  onMeta: (meta: PageTelemetry) => void;
  onRunLoaded?: (study: string) => void;
}) {
  const { params, setQuery } = useRouter();
  const rawTab = params.get("tab") || "overview";
  const tab: JobTab =
    rawTab === "artifacts" || rawTab === "logs" || rawTab === "hardware" ? rawTab : "overview";
  const scale = (params.get("scale") === "log" ? "log" : "linear") as "linear" | "log";

  const snap = useSnapshot<JobDetailResponse>(
    async (signal) => {
      const res = await postOp<JobDetailResponse>(
        "job_detail",
        { run: runId, job: jobKey, max_points: 500 },
        signal
      );
      onRunLoaded?.(res.run.study);
      return res;
    },
    [runId, jobKey],
    { autoMs, refreshSignal }
  );

  onMeta({ loading: snap.loading, error: snap.error, updatedAt: snap.updatedAt });
  const detail = snap.data;

  if (!detail) {
    return (
      <div className="py-16 text-center text-sm text-slate-400">
        {snap.loading ? `Loading job ${jobKey}…` : "Job not found."}
      </div>
    );
  }

  const { job, parents, children, specs, series, files, files_hidden, node } = detail;
  const elapsed =
    job.started_at !== null
      ? formatDuration((job.ended_at ?? Date.now() / 1000) - job.started_at)
      : job.reused
        ? "reused"
        : "—";
  const progress = job.live?.progress;
  const pct =
    progress?.step !== undefined && progress?.step !== null && progress?.total
      ? Math.min(100, Math.round((progress.step / progress.total) * 100))
      : null;

  const tabs: Array<{ id: JobTab; label: string; icon: typeof LineChart; count?: number }> = [
    { id: "overview", label: "Overview & Curves", icon: LineChart, count: series.length },
    { id: "artifacts", label: "Artifacts & Checkpoints", icon: FileText, count: files.length },
    { id: "logs", label: "Logs & Events", icon: Terminal },
    { id: "hardware", label: "Hardware & Config", icon: Cpu },
  ];

  return (
    <div className="space-y-5">
      <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/75 p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="font-mono text-lg font-semibold text-white">{job.key}</h1>
              <StatusBadge status={job.status} />
              {job.reused && (
                <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
                  reused{job.from_run ? ` from ${job.from_run}` : ""}
                </span>
              )}
              {detail.run.scores_hidden && <SealedChip label="confirm sealed" />}
            </div>
            <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-slate-400 tabular-nums">
              <span>stage <strong className="text-slate-200">{job.stage}</strong></span>
              {job.arm && (
                <>
                  <span>·</span>
                  <span>arm <strong className="text-slate-200">{job.arm}</strong></span>
                </>
              )}
              <span>·</span>
              <span>seed <strong className="text-slate-200">{job.seed}</strong></span>
              <span>·</span>
              <span>attempt {job.attempt || 0}</span>
              <span>·</span>
              <span>time {elapsed}</span>
              {progress?.eta_seconds ? (
                <>
                  <span>·</span>
                  <span className="text-sky-300">ETA {formatDuration(progress.eta_seconds)}</span>
                </>
              ) : null}
              {node && (
                <>
                  <span>·</span>
                  <Link to="/machines" className="font-mono text-sky-300 hover:underline">
                    {node.name}
                  </Link>
                </>
              )}
            </div>
          </div>

          <Link
            to={`/runs/${encodeURIComponent(runId)}`}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 hover:border-slate-500"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to {runId}
          </Link>
        </div>

        {(parents.length > 0 || children.length > 0) && (
          <div className="flex flex-wrap items-center gap-2 border-t border-slate-800 pt-3 text-xs">
            {parents.map((p) => (
              <Link
                key={p.id}
                to={`/runs/${encodeURIComponent(runId)}/jobs/${encodeURIComponent(p.key)}`}
                className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200 hover:border-sky-500 hover:text-sky-200"
              >
                <ArrowLeft className="h-3 w-3 text-slate-400" />
                <span className="text-slate-400">Parent ({p.stage}):</span>
                <span className="font-mono">{p.key}</span>
              </Link>
            ))}
            {children.map((c) => (
              <Link
                key={c.id}
                to={`/runs/${encodeURIComponent(runId)}/jobs/${encodeURIComponent(c.key)}`}
                className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200 hover:border-sky-500 hover:text-sky-200"
              >
                <span className="text-slate-400">Child ({c.stage}):</span>
                <span className="font-mono">{c.key}</span>
                <ArrowRight className="h-3 w-3 text-slate-400" />
              </Link>
            ))}
          </div>
        )}
      </div>

      {detail.run.scores_hidden && <ConfirmLockBanner />}

      <div className="flex flex-wrap gap-1 border-b border-slate-800">
        {tabs.map((t) => {
          const Icon = t.icon;
          const active = tab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setQuery({ tab: t.id === "overview" ? null : t.id })}
              className={`inline-flex items-center gap-1.5 border-b-2 px-3.5 py-2 text-xs font-medium transition ${
                active
                  ? "border-sky-400 text-sky-300"
                  : "border-transparent text-slate-400 hover:text-slate-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {t.label}
              {t.count !== undefined && (
                <span className="rounded-full bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300 tabular-nums">
                  {t.count}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {tab === "overview" && (
        <div className="space-y-5">
          {job.failure && job.status !== "done" && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-950/35 p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-rose-200">
                <AlertTriangle className="h-4 w-4 text-rose-400" />
                Failure ({job.failure.kind || "error"}): {job.failure.message || job.failure.reason}
              </div>
              {job.failure.traceback && (
                <pre className="mt-3 max-h-80 overflow-auto rounded-lg border border-rose-500/20 bg-slate-950/80 p-3 font-mono text-xs text-rose-100">
                  {job.failure.traceback}
                </pre>
              )}
            </div>
          )}

          {progress && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300 tabular-nums">
                <span>
                  {progress.phase ? `${progress.phase} · ` : ""}
                  step {progress.step ?? "—"}
                  {progress.total ? ` / ${progress.total}` : ""}
                  {pct !== null ? ` (${pct}%)` : ""}
                </span>
                <span className="text-slate-400">
                  {progress.steps_per_sec ? `${progress.steps_per_sec.toFixed(2)} steps/s` : ""}
                  {progress.eta_seconds ? ` · ETA ${formatDuration(progress.eta_seconds)}` : ""}
                </span>
              </div>
              {pct !== null && (
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-800">
                  <div className="h-full bg-sky-400" style={{ width: `${pct}%` }} />
                </div>
              )}
            </div>
          )}

          <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase tracking-wider text-slate-400">
                  <th className="px-4 py-2.5">Metric</th>
                  <th className="px-3 py-2.5 text-right">Last</th>
                  <th className="px-3 py-2.5 text-right">Min</th>
                  <th className="px-3 py-2.5 text-right">Max</th>
                  <th className="px-3 py-2.5 text-right">Points</th>
                  <th className="px-4 py-2.5 text-right">Sparkline</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {series.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="px-4 py-6 text-center text-slate-500">
                      {detail.run.scores_hidden
                        ? "Claim metrics are sealed until this confirm run finishes."
                        : "No metrics logged yet."}
                    </td>
                  </tr>
                ) : (
                  series.map((s) => {
                    const spec = specs[s.metric];
                    return (
                      <tr key={s.metric} className="hover:bg-slate-800/40">
                        <td className="px-4 py-2 text-xs">
                          <span className="font-medium text-slate-100">{spec?.label || s.metric}</span>
                          {spec?.label && spec.label !== s.metric && (
                            <span className="ml-1.5 font-mono text-[11px] text-slate-500">
                              {s.metric}
                            </span>
                          )}
                          {s.warning && (
                            <span className="ml-2 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                              ⚠ {s.warning.kind} {s.warning.limit}
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-xs text-white tabular-nums">
                          {formatMetricValue(s.last, spec)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-xs text-slate-400 tabular-nums">
                          {formatMetricValue(s.min, spec)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-xs text-slate-400 tabular-nums">
                          {formatMetricValue(s.max, spec)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-xs text-slate-400 tabular-nums">
                          {s.count}
                        </td>
                        <td className="px-4 py-2 text-right">
                          <Sparkline values={s.spark} />
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          {series.filter((s) => (s.points?.length ?? 0) > 1).length > 0 && (
            <div className="grid gap-4 lg:grid-cols-2">
              {series
                .filter((s) => (s.points?.length ?? 0) > 1)
                .map((s, idx) => (
                  <TimeSeriesChart
                    key={s.metric}
                    title={specs[s.metric]?.label || s.metric}
                    spec={specs[s.metric]}
                    scale={scale}
                    onScaleChange={(next) => setQuery({ scale: next === "linear" ? null : next })}
                    series={[
                      {
                        id: s.metric,
                        label: s.metric,
                        color: SERIES_COLORS[idx % SERIES_COLORS.length],
                        points: s.points ?? [],
                      },
                    ]}
                  />
                ))}
            </div>
          )}
        </div>
      )}

      {tab === "artifacts" && (
        <ArtifactViewer runId={runId} files={files} hidden={files_hidden} />
      )}

      {tab === "logs" && (
        <LogViewer runId={runId} jobKey={job.key} refreshSignal={refreshSignal} />
      )}

      {tab === "hardware" && (
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <h3 className="mb-3 font-semibold uppercase tracking-wider text-slate-400">
              Hardware &amp; Measured Usage
            </h3>
            <dl className="grid grid-cols-2 gap-y-2 tabular-nums">
              <dt className="text-slate-400">Hardware</dt>
              <dd className="text-slate-100">{job.hardware?.label || node?.gpu_model || "—"}</dd>
              <dt className="text-slate-400">Fingerprint</dt>
              <dd className="truncate font-mono text-slate-300" title={job.hardware?.fingerprint}>
                {job.hardware?.fingerprint || "—"}
              </dd>
              <dt className="text-slate-400">Requested Resources</dt>
              <dd className="text-slate-100">
                {job.resources
                  ? `${job.resources.gpus} GPU · ${job.resources.cpus} CPU${
                      job.resources.vram_gb ? ` · ${job.resources.vram_gb} GB VRAM` : ""
                    }`
                  : "—"}
              </dd>
              <dt className="text-slate-400">Peak GPU Memory</dt>
              <dd className="text-slate-100">
                {job.usage?.peak_gpu_gb !== undefined ? `${job.usage.peak_gpu_gb.toFixed(2)} GB` : "—"}
              </dd>
              <dt className="text-slate-400">Mean GPU Util</dt>
              <dd className="text-slate-100">
                {job.usage?.gpu_percent !== undefined ? `${Math.round(job.usage.gpu_percent)}%` : "—"}
              </dd>
              <dt className="text-slate-400">Compile Wait</dt>
              <dd className="text-slate-100">
                {job.usage?.compile_wait !== undefined ? formatDuration(job.usage.compile_wait) : "—"}
              </dd>
              <dt className="text-slate-400">Resumed From</dt>
              <dd className="text-slate-100">
                {job.resumed_from !== null ? `step ${job.resumed_from}` : "fresh attempt"}
              </dd>
            </dl>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <h3 className="mb-3 font-semibold uppercase tracking-wider text-slate-400">
              Resolved Parameters &amp; Datasets
            </h3>
            <pre className="max-h-60 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-slate-200">
              {JSON.stringify({ params: job.params, axes: job.axes }, null, 2)}
            </pre>
            {job.datasets.length > 0 && (
              <div className="mt-3 space-y-1">
                <div className="font-semibold text-slate-400">Datasets</div>
                {job.datasets.map((d) => (
                  <div
                    key={`${d.name}:${d.part}`}
                    className="flex items-center justify-between rounded bg-slate-950 px-2.5 py-1 font-mono"
                  >
                    <span className="text-slate-200">
                      {d.name} ({d.part}){d.sealed ? " [sealed]" : ""}
                    </span>
                    <span className="text-slate-500">{d.sha256.slice(0, 12)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
