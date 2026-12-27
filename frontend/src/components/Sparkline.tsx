export function Sparkline({
  values,
  width = 88,
  height = 22,
  color = "#38bdf8",
}: {
  values: number[];
  width?: number;
  height?: number;
  color?: string;
}) {
  const clean = values.filter((v) => Number.isFinite(v));
  if (clean.length === 0) return <span className="text-slate-600">—</span>;
  if (clean.length === 1) {
    return (
      <svg width={width} height={height} className="inline-block align-middle">
        <circle cx={width / 2} cy={height / 2} r={2.5} fill={color} />
      </svg>
    );
  }
  const min = Math.min(...clean);
  const max = Math.max(...clean);
  const span = max - min || 1;
  const pad = 2;
  const pts = clean
    .map((v, i) => {
      const x = pad + (i / (clean.length - 1)) * (width - pad * 2);
      const y = height - pad - ((v - min) / span) * (height - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg width={width} height={height} className="inline-block align-middle" aria-hidden="true">
      <polyline fill="none" stroke={color} strokeWidth={1.6} points={pts} strokeLinejoin="round" />
    </svg>
  );
}
