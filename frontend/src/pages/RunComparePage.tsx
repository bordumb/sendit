import { useMemo } from "react";
import { ArrowLeft } from "lucide-react";
import { postOp } from "../api/client";
import type { MetricPoint, MetricSeries, MetricsResponse } from "../api/types";
import { ConfirmLockBanner, SealedChip, StatusBadge } from "../components/Badges";
import { SERIES_COLORS, TimeSeriesChart, type ChartSeries } from "../components/TimeSeriesChart";
import type { AutoInterval } from "../hooks/useSnapshot";
import { useSnapshot } from "../hooks/useSnapshot";
import { Link, useRouter } from "../router/router";
import { formatMetricValue } from "../utils/format";
import type { PageTelemetry } from "./DashboardPage";

function buildArmMeanPoints(seriesList: MetricSeries[]): MetricPoint[] {
  const byStep = new Map<number, number[]>();
  for (const s of seriesList) {
    const pts = s.points ?? [];
    pts.forEach((pt, idx) => {
      const step = pt.step ?? idx;
      const arr = byStep.get(step) ?? [];
      arr.push(pt.value);
      byStep.set(step, arr);
    });
  }
  return Array.from(byStep.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([step, vals]) => ({
      step,
      time: null,
      value: vals.reduce((a, b) => a + b, 0) / vals.length,
    }));
}

export function RunComparePage({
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
  const group = params.get("group") || "";
  const selectedMetric = params.get("metric") || "";
  const scale = (params.get("scale") === "log" ? "log" : "linear") as "linear" | "log";
  const curveMode = params.get("curves") === "seeds" ? "seeds" : "mean";

  const snap = useSnapshot<MetricsResponse>(
    async (signal) => {
      const res = await postOp<MetricsResponse>(
        "metrics",
        {
          run: runId,
          group: group || undefined,
          full: true,
          max_points: 500,
        },
        signal
      );
      onRunLoaded?.(res.study);
      return res;
    },
    [runId, group],
    { autoMs, refreshSignal }
  );

  onMeta({ loading: snap.loading, error: snap.error, updatedAt: snap.updatedAt });
  const data = snap.data;

  const groups = useMemo(() => {
    const set = new Set<string>();
    for (const s of data?.series ?? []) {
      if (s.group) set.add(s.group);
    }
    for (const spec of Object.values(data?.specs ?? {})) {
      if (spec.group) set.add(spec.group);
    }
    return Array.from(set).sort();
  }, [data]);

  const metricNames = useMemo(() => {
    const names = Array.from(new Set((data?.series ?? []).map((s) => s.metric))).sort();
    return names;
  }, [data]);

  const activeMetric = selectedMetric && metricNames.includes(selectedMetric) ? selectedMetric : metricNames[0] || "";

  // Group series for the selected metric into Arm × Seed spread rows (never hiding individual seeds).
  const spreadTable = useMemo(() => {
    if (!data || !activeMetric) return { seeds: [] as number[], rows: [] as Array<{ arm: string; mean: number; bySeed: Map<number, MetricSeries> }>, bestArm: "" };
    const rowsForMetric = data.series.filter((s) => s.metric === activeMetric);
    const seedSet = new Set<number>();
    const armMap = new Map<string, Map<number, MetricSeries>>();
    for (const s of rowsForMetric) {
      seedSet.add(s.seed);
      const arm = s.arm || "(default)";
      const map = armMap.get(arm) ?? new Map<number, MetricSeries>();
      map.set(s.seed, s);
      armMap.set(arm, map);
    }
    const seeds = Array.from(seedSet).sort((a, b) => a - b);
    const rows = Array.from(armMap.entries())
      .map(([arm, bySeed]) => {
        const vals = Array.from(bySeed.values()).map((s) => s.last);
        const mean = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
        return { arm, mean, bySeed };
      })
      .sort((a, b) => a.arm.localeCompare(b.arm));

    const goal = data.specs[activeMetric]?.goal;
    let bestArm = "";
    if (rows.length > 1 && (goal === "higher" || goal === "lower")) {
      bestArm = rows.reduce((best, cur) =>
        goal === "higher" ? (cur.mean > best.mean ? cur : best) : cur.mean < best.mean ? cur : best
      ).arm;
    }
    return { seeds, rows, bestArm };
  }, [data, activeMetric]);

  const chartSeries = useMemo<ChartSeries[]>(() => {
    if (!data || !activeMetric) return [];
    const matching = data.series.filter((s) => s.metric === activeMetric);
    const byArm = new Map<string, MetricSeries[]>();
    for (const s of matching) {
      const arm = s.arm || "(default)";
      const list = byArm.get(arm) ?? [];
      list.push(s);
      byArm.set(arm, list);
    }
    const out: ChartSeries[] = [];
    Array.from(byArm.entries())
      .sort((a, b) => a[0].localeCompare(b[0]))
      .forEach(([arm, list], armIdx) => {
        const color = SERIES_COLORS[armIdx % SERIES_COLORS.length];
        if (curveMode === "mean") {
          const meanPts = buildArmMeanPoints(list);
          out.push({ id: `mean:${arm}`, label: `${arm} (mean)`, color, points: meanPts });
          list.forEach((s) => {
            out.push({
              id: `seed:${arm}:${s.seed}`,
              label: `${arm} · s${s.seed}`,
              color,
              points: s.points ?? [],
              muted: true,
              dashed: true,
            });
          });
        } else {
          list.forEach((s, seedIdx) => {
            out.push({
              id: `seed:${arm}:${s.seed}`,
              label: `${arm} · seed ${s.seed}`,
              color: SERIES_COLORS[(armIdx * 3 + seedIdx) % SERIES_COLORS.length],
              points: s.points ?? [],
            });
          });
        }
      });
    return out;
  }, [data, activeMetric, curveMode]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Link
              to={`/runs/${encodeURIComponent(runId)}`}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-300 hover:border-slate-500"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Run Board
            </Link>
            <h1 className="text-lg font-semibold text-white">
              Arm × Seed Comparison · <span className="font-mono text-sky-300">{runId}</span>
            </h1>
            {data && <StatusBadge status={data.mode} />}
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Every seed is shown individually beside each arm mean; curves are server-downsampled (≤ 500
            min/max-preserving points).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {groups.length > 0 && (
            <div className="inline-flex overflow-hidden rounded-lg border border-slate-700 bg-slate-900">
              <button
                type="button"
                onClick={() => setQuery({ group: null })}
                className={`px-2.5 py-1.5 ${
                  !group ? "bg-sky-500/20 text-sky-200" : "text-slate-400 hover:text-slate-100"
                }`}
              >
                All groups
              </button>
              {groups.map((g) => (
                <button
                  key={g}
                  type="button"
                  onClick={() => setQuery({ group: g })}
                  className={`px-2.5 py-1.5 ${
                    group === g ? "bg-sky-500/20 text-sky-200" : "text-slate-400 hover:text-slate-100"
                  }`}
                >
                  {g}
                </button>
              ))}
            </div>
          )}
          <div className="inline-flex overflow-hidden rounded-lg border border-slate-700 bg-slate-900">
            {(
              [
                ["mean", "Mean + seeds"],
                ["seeds", "Individual seeds"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setQuery({ curves: k === "mean" ? null : k })}
                className={`px-2.5 py-1.5 ${
                  curveMode === k ? "bg-sky-500/20 text-sky-200" : "text-slate-400 hover:text-slate-100"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {data?.scores_hidden && <ConfirmLockBanner />}

      {metricNames.length === 0 ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-8 text-center text-sm text-slate-400">
          {data?.scores_hidden ? (
            <div className="flex flex-col items-center gap-2">
              <SealedChip label="Claim metrics sealed until run finishes" />
              <span>No non-claim metrics logged yet for this group.</span>
            </div>
          ) : snap.loading ? (
            "Loading metrics…"
          ) : (
            "No metrics recorded yet."
          )}
        </div>
      ) : (
        <>
          <div className="flex flex-wrap gap-1.5">
            {metricNames.map((name) => {
              const label = data?.specs[name]?.label || name;
              const isSelected = name === activeMetric;
              return (
                <button
                  key={name}
                  type="button"
                  onClick={() => setQuery({ metric: name })}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                    isSelected
                      ? "border-sky-500 bg-sky-500/20 text-sky-200"
                      : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-600 hover:text-slate-100"
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>

          <section className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase tracking-wider text-slate-400">
                    <th className="px-4 py-2.5">Arm</th>
                    <th className="px-3 py-2.5 text-right">Mean</th>
                    {spreadTable.seeds.map((seed) => (
                      <th key={seed} className="px-3 py-2.5 text-right font-mono">
                        seed {seed}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {spreadTable.rows.map((row) => {
                    const isBest = row.arm === spreadTable.bestArm;
                    const spec = data?.specs[activeMetric];
                    return (
                      <tr
                        key={row.arm}
                        className={isBest ? "bg-emerald-500/10" : "hover:bg-slate-800/40"}
                      >
                        <td className="px-4 py-2.5 font-mono text-xs font-semibold text-slate-100">
                          {row.arm}
                          {isBest && (
                            <span className="ml-2 rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
                              best
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-xs font-semibold text-white tabular-nums">
                          {formatMetricValue(row.mean, spec)}
                        </td>
                        {spreadTable.seeds.map((seed) => {
                          const cell = row.bySeed.get(seed);
                          return (
                            <td
                              key={seed}
                              className="px-3 py-2.5 text-right font-mono text-xs text-slate-300 tabular-nums"
                            >
                              {cell ? (
                                <Link
                                  to={`/runs/${encodeURIComponent(runId)}/jobs/${encodeURIComponent(cell.job)}`}
                                  className="hover:text-sky-300 hover:underline"
                                >
                                  {formatMetricValue(cell.last, spec)}
                                </Link>
                              ) : (
                                <span className="text-slate-600">—</span>
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <TimeSeriesChart
            title={`${data?.specs[activeMetric]?.label || activeMetric} (${activeMetric})`}
            series={chartSeries}
            spec={data?.specs[activeMetric]}
            scale={scale}
            onScaleChange={(next) => setQuery({ scale: next === "linear" ? null : next })}
            height={280}
          />
        </>
      )}
    </div>
  );
}
