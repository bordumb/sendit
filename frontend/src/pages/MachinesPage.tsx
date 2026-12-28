import { postOp } from "../api/client";
import type { MachinesResponse } from "../api/types";
import { MetricCard, StatusBadge } from "../components/Badges";
import type { AutoInterval } from "../hooks/useSnapshot";
import { useSnapshot } from "../hooks/useSnapshot";
import { Link, useRouter } from "../router/router";
import { formatDuration, formatUsd } from "../utils/format";
import type { PageTelemetry } from "./DashboardPage";

export function MachinesPage({
  autoMs,
  refreshSignal,
  onMeta,
}: {
  autoMs: AutoInterval;
  refreshSignal: number;
  onMeta: (meta: PageTelemetry) => void;
}) {
  const { params, setQuery } = useRouter();
  const filter = params.get("filter") || "all";

  const snap = useSnapshot<MachinesResponse>(
    (signal) =>
      postOp<MachinesResponse>(
        "machines",
        {
          active_only: filter === "active",
          no_stock: filter === "no_stock",
          limit: 150,
          offset: 0,
        },
        signal
      ),
    [filter],
    { autoMs, refreshSignal }
  );

  onMeta({ loading: snap.loading, error: snap.error, updatedAt: snap.updatedAt });
  const data = snap.data;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-white">Fleet & Cost Efficiency</h1>
          <p className="text-xs text-slate-400">
            Live GPU load, startup overhead (boot + install), and spend across cloud and local workers
          </p>
        </div>
        <div className="inline-flex overflow-hidden rounded-lg border border-slate-700 bg-slate-900 text-xs">
          {(
            [
              ["all", "All Nodes"],
              ["active", "Active Only"],
              ["no_stock", "Out of Stock"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setQuery({ filter: key === "all" ? null : key })}
              className={`px-3 py-1.5 ${
                filter === key ? "bg-sky-500/20 text-sky-200" : "text-slate-400 hover:text-slate-100"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {data && (
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricCard
            label="Active Nodes"
            value={data.summary.active_count}
            sub={`${data.summary.active_gpus} GPUs${
              data.summary.avg_gpu_percent !== null ? ` · avg ${data.summary.avg_gpu_percent}%` : ""
            }`}
            accent={data.summary.active_count > 0 ? "sky" : "default"}
          />
          <MetricCard
            label="Current Burn"
            value={`$${data.summary.burn_rate_usd_hr.toFixed(2)}/h`}
            sub="Paid active machines"
          />
          <MetricCard
            label="Total Spend"
            value={formatUsd(data.summary.total_spent_usd)}
            sub="Across recorded runs"
          />
          <MetricCard
            label="Startup Overhead"
            value={formatUsd(data.summary.startup_waste_usd)}
            sub="Boot + install before first job"
            accent={data.summary.startup_waste_usd > 1 ? "amber" : "default"}
          />
        </section>
      )}

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase tracking-wider text-slate-400">
                <th className="px-4 py-2.5">Machine</th>
                <th className="px-3 py-2.5">Run</th>
                <th className="px-3 py-2.5">Status</th>
                <th className="px-3 py-2.5">Hardware</th>
                <th className="px-3 py-2.5">Startup</th>
                <th className="px-3 py-2.5">Live Load</th>
                <th className="px-4 py-2.5 text-right">Rate / Spent</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {!data || data.items.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                    No machines recorded for this filter.
                  </td>
                </tr>
              ) : (
                data.items.map((m) => {
                  const startup =
                    m.boot_seconds !== null || m.prepare_seconds !== null
                      ? `boot ${Math.round(m.boot_seconds ?? 0)}s · inst ${Math.round(m.prepare_seconds ?? 0)}s`
                      : "—";
                  const loadParts: string[] = [];
                  if (m.live?.gpu_percent !== undefined) loadParts.push(`GPU ${Math.round(m.live.gpu_percent)}%`);
                  if (m.live?.vram_gb !== undefined) {
                    const tot = m.live.vram_total_gb ?? m.vram_gb;
                    loadParts.push(`VRAM ${m.live.vram_gb.toFixed(1)}${tot ? `/${Math.round(tot)}G` : "G"}`);
                  }
                  if (m.live?.cpu_percent !== undefined) loadParts.push(`CPU ${Math.round(m.live.cpu_percent)}%`);
                  if (m.live?.running) loadParts.push(`${m.live.running} jobs`);
                  return (
                    <tr key={`${m.run}:${m.name}`} className="hover:bg-slate-800/40">
                      <td className="px-4 py-2.5 font-mono text-xs text-slate-200">{m.name}</td>
                      <td className="px-3 py-2.5">
                        {m.run ? (
                          <Link
                            to={`/runs/${encodeURIComponent(m.run)}`}
                            className="font-mono text-xs text-sky-300 hover:underline"
                          >
                            {m.run}
                          </Link>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="px-3 py-2.5">
                        <StatusBadge status={m.no_stock ? "stopped" : m.status} />
                      </td>
                      <td className="px-3 py-2.5 text-xs text-slate-300">
                        {m.gpus > 0
                          ? `${m.gpus} × ${m.gpu_model || "GPU"}${m.vram_gb ? ` ${Math.round(m.vram_gb)}G` : ""}`
                          : m.local
                            ? `Local CPU (${m.cpus ?? "?"}c)`
                            : `CPU (${m.cpus ?? "?"}c)`}
                      </td>
                      <td className="px-3 py-2.5 text-xs text-slate-400 tabular-nums">{startup}</td>
                      <td className="px-3 py-2.5 text-xs text-slate-300 tabular-nums">
                        {loadParts.join(" · ") || m.reason || "—"}
                      </td>
                      <td className="px-4 py-2.5 text-right text-xs text-slate-300 tabular-nums">
                        <div>${m.hourly_usd.toFixed(2)}/h</div>
                        <div className="text-slate-500">
                          {formatUsd(m.spent_usd)} · {formatDuration(m.duration_seconds)}
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
