import { useMemo, useState } from "react";
import { Download } from "lucide-react";
import type { MetricPoint, MetricSpec } from "../api/types";
import { downloadCsv, formatMetricValue } from "../utils/format";

export interface ChartSeries {
  id: string;
  label: string;
  color: string;
  points: MetricPoint[];
  dashed?: boolean;
  muted?: boolean;
}

export const SERIES_COLORS = [
  "#38bdf8", // sky
  "#fb923c", // orange
  "#34d399", // emerald
  "#c084fc", // violet
  "#f472b6", // pink
  "#facc15", // yellow
  "#2dd4bf", // teal
  "#f87171", // rose
];

export function TimeSeriesChart({
  title,
  series,
  spec,
  scale,
  onScaleChange,
  height = 240,
}: {
  title: string;
  series: ChartSeries[];
  spec?: MetricSpec;
  scale: "linear" | "log";
  onScaleChange?: (next: "linear" | "log") => void;
  height?: number;
}) {
  const [hidden, setHidden] = useState<Set<string>>(() => new Set());
  const [hoverX, setHoverX] = useState<number | null>(null);

  const visible = useMemo(
    () => series.filter((s) => !hidden.has(s.id) && s.points.length > 0),
    [series, hidden]
  );

  const layout = useMemo(() => {
    const W = 760;
    const H = height;
    const padL = 62;
    const padR = 16;
    const padT = 14;
    const padB = 28;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const allX: number[] = [];
    const allY: number[] = [];
    for (const s of visible) {
      s.points.forEach((pt, idx) => {
        const x = pt.step ?? idx;
        const y = pt.value;
        if (Number.isFinite(x) && Number.isFinite(y)) {
          if (scale === "log" && y <= 0) return;
          allX.push(x);
          allY.push(scale === "log" ? Math.log10(y) : y);
        }
      });
    }
    const minX = allX.length ? Math.min(...allX) : 0;
    const maxX = allX.length ? Math.max(...allX) : 1;
    const rawMinY = allY.length ? Math.min(...allY) : 0;
    const rawMaxY = allY.length ? Math.max(...allY) : 1;
    const padY = (rawMaxY - rawMinY) * 0.06 || 0.5;
    const minY = rawMinY - padY;
    const maxY = rawMaxY + padY;

    const xOf = (x: number) => padL + ((x - minX) / (maxX - minX || 1)) * plotW;
    const yOf = (rawVal: number) => {
      const y = scale === "log" ? Math.log10(Math.max(rawVal, 1e-12)) : rawVal;
      return padT + plotH - ((y - minY) / (maxY - minY || 1)) * plotH;
    };

    const yTicks = Array.from({ length: 5 }, (_, i) => {
      const frac = i / 4;
      const val = minY + frac * (maxY - minY);
      const display = scale === "log" ? 10 ** val : val;
      return { y: padT + plotH - frac * plotH, display };
    });

    const xTicks = Array.from({ length: 5 }, (_, i) => {
      const frac = i / 4;
      const val = minX + frac * (maxX - minX);
      return { x: padL + frac * plotW, display: Math.round(val) };
    });

    return { W, H, padL, padR, padT, padB, plotW, plotH, minX, maxX, minY, maxY, xOf, yOf, yTicks, xTicks };
  }, [visible, height, scale]);

  const hoverDetails = useMemo(() => {
    if (hoverX === null || visible.length === 0) return null;
    const frac = Math.max(0, Math.min(1, (hoverX - layout.padL) / (layout.plotW || 1)));
    const targetX = layout.minX + frac * (layout.maxX - layout.minX);
    const items = visible.map((s) => {
      let best = s.points[0];
      let bestDist = Infinity;
      s.points.forEach((pt, idx) => {
        const px = pt.step ?? idx;
        const d = Math.abs(px - targetX);
        if (d < bestDist) {
          bestDist = d;
          best = pt;
        }
      });
      return { id: s.id, label: s.label, color: s.color, step: best.step, value: best.value };
    });
    return { targetX: Math.round(targetX), items };
  }, [hoverX, visible, layout]);

  const toggle = (id: string) => {
    setHidden((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleExport = () => {
    const rows: Array<Array<string | number | null>> = [];
    for (const s of visible) {
      for (const pt of s.points) {
        rows.push([s.label, pt.step ?? "", pt.time ?? "", pt.value]);
      }
    }
    downloadCsv(`${title.replace(/[^a-z0-9_-]+/gi, "_")}.csv`, ["series", "step", "time", "value"], rows);
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
          {spec?.goal && spec.goal !== "info" && (
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[11px] text-slate-400">
              {spec.goal === "lower" ? "↓ lower better" : "↑ higher better"}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 text-xs">
          {onScaleChange && (
            <div className="inline-flex overflow-hidden rounded-md border border-slate-700 bg-slate-950">
              {(["linear", "log"] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => onScaleChange(mode)}
                  className={`px-2 py-1 capitalize ${
                    scale === mode ? "bg-sky-500/20 text-sky-300" : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          )}
          <button
            type="button"
            onClick={handleExport}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-slate-300 hover:border-slate-500 hover:text-white"
            title="Export visible points as CSV"
          >
            <Download className="h-3.5 w-3.5" />
            CSV
          </button>
        </div>
      </div>

      {visible.length === 0 ? (
        <div className="flex h-40 items-center justify-center text-sm text-slate-500">
          No finite points to plot{scale === "log" ? " (log scale requires positive values)" : ""}.
        </div>
      ) : (
        <div className="relative">
          <svg
            viewBox={`0 0 ${layout.W} ${layout.H}`}
            className="w-full select-none"
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const x = ((e.clientX - rect.left) / rect.width) * layout.W;
              if (x >= layout.padL && x <= layout.W - layout.padR) setHoverX(x);
              else setHoverX(null);
            }}
            onMouseLeave={() => setHoverX(null)}
          >
            {layout.yTicks.map((t, idx) => (
              <g key={idx}>
                <line
                  x1={layout.padL}
                  x2={layout.W - layout.padR}
                  y1={t.y}
                  y2={t.y}
                  stroke="#1e293b"
                  strokeWidth={1}
                />
                <text
                  x={layout.padL - 8}
                  y={t.y + 4}
                  textAnchor="end"
                  fill="#94a3b8"
                  fontSize="11"
                  className="tabular-nums"
                >
                  {formatMetricValue(t.display, spec)}
                </text>
              </g>
            ))}
            {layout.xTicks.map((t, idx) => (
              <text
                key={idx}
                x={t.x}
                y={layout.H - 6}
                textAnchor="middle"
                fill="#94a3b8"
                fontSize="11"
                className="tabular-nums"
              >
                {t.display}
              </text>
            ))}
            {visible.map((s) => {
              const coords = s.points
                .map((pt, idx) => {
                  const x = pt.step ?? idx;
                  if (scale === "log" && pt.value <= 0) return null;
                  return `${layout.xOf(x).toFixed(1)},${layout.yOf(pt.value).toFixed(1)}`;
                })
                .filter(Boolean)
                .join(" ");
              if (!coords) return null;
              return (
                <polyline
                  key={s.id}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={s.muted ? 1.2 : 2}
                  strokeOpacity={s.muted ? 0.45 : 0.95}
                  strokeDasharray={s.dashed ? "5 3" : undefined}
                  strokeLinejoin="round"
                  points={coords}
                />
              );
            })}
            {hoverX !== null && (
              <line
                x1={hoverX}
                x2={hoverX}
                y1={layout.padT}
                y2={layout.H - layout.padB}
                stroke="#64748b"
                strokeDasharray="3 3"
              />
            )}
          </svg>
          {hoverDetails && (
            <div className="pointer-events-none mt-2 flex flex-wrap items-center gap-3 rounded-lg border border-slate-800 bg-slate-950/90 px-3 py-1.5 text-xs tabular-nums">
              <span className="font-medium text-slate-400">step ≈ {hoverDetails.targetX}</span>
              {hoverDetails.items.slice(0, 8).map((item) => (
                <span key={item.id} className="inline-flex items-center gap-1.5 text-slate-200">
                  <span className="h-2 w-2 rounded-full" style={{ backgroundColor: item.color }} />
                  <span className="text-slate-400">{item.label}:</span>
                  <span>{formatMetricValue(item.value, spec)}</span>
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {series.length > 1 && (
        <div className="mt-3 flex flex-wrap gap-2">
          {series.map((s) => {
            const isOff = hidden.has(s.id);
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => toggle(s.id)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs transition ${
                  isOff
                    ? "border-slate-800 bg-slate-950/40 text-slate-600 line-through"
                    : "border-slate-700 bg-slate-950 text-slate-200 hover:border-slate-500"
                }`}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: s.color, opacity: isOff ? 0.3 : 1 }}
                />
                {s.label}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
