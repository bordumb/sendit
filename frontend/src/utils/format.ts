import type { MetricSpec } from "../api/types";

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const remS = s % 60;
  if (m < 60) return remS ? `${m}m ${remS}s` : `${m}m`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  return remM ? `${h}h ${remM}m` : `${h}h`;
}

export function formatRelativeTime(epochSeconds: number | null | undefined): string {
  if (!epochSeconds) return "—";
  const delta = Math.max(0, Math.round(Date.now() / 1000 - epochSeconds));
  if (delta < 5) return "just now";
  if (delta < 60) return `${delta}s ago`;
  if (delta < 3600) return `${Math.floor(delta / 60)}m ago`;
  if (delta < 86400) return `${Math.floor(delta / 3600)}h ago`;
  return `${Math.floor(delta / 86400)}d ago`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

export function formatUsd(amount: number | null | undefined): string {
  if (amount === null || amount === undefined || !Number.isFinite(amount)) return "—";
  return `$${amount.toFixed(2)}`;
}

export function formatMetricValue(value: number | null | undefined, spec?: MetricSpec): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const fmt = spec?.format;
  if (fmt) {
    const pctMatch = fmt.match(/^\.(\d+)%$/);
    if (pctMatch) {
      return `${(value * 100).toFixed(Number(pctMatch[1]))}%`;
    }
    const fixedMatch = fmt.match(/^\.(\d+)f$/);
    if (fixedMatch) {
      return value.toFixed(Number(fixedMatch[1]));
    }
    const expMatch = fmt.match(/^\.(\d+)e$/i);
    if (expMatch) {
      return value.toExponential(Number(expMatch[1]));
    }
    const genMatch = fmt.match(/^\.(\d+)g$/i);
    if (genMatch) {
      return Number(value.toPrecision(Number(genMatch[1]))).toString();
    }
  }
  if (Math.abs(value) >= 1e5 || (value !== 0 && Math.abs(value) < 1e-3)) {
    return value.toExponential(2);
  }
  return Number(value.toPrecision(4)).toString();
}

export function downloadCsv(filename: string, headers: string[], rows: Array<Array<string | number | null | undefined>>) {
  const esc = (cell: string | number | null | undefined) => {
    const s = cell === null || cell === undefined ? "" : String(cell);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const body = [headers.map(esc).join(","), ...rows.map((r) => r.map(esc).join(","))].join("\n");
  const blob = new Blob([body], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
