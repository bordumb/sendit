import React, { useEffect, useState } from "react";
import {
  Activity,
  ChevronRight,
  Cpu,
  FlaskConical,
  LayoutDashboard,
  ListChecks,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  ShieldCheck,
  WifiOff,
} from "lucide-react";
import type { AutoInterval } from "../hooks/useSnapshot";
import { Link, useRouter } from "../router/router";

export interface BreadcrumbItem {
  label: string;
  to?: string;
}

export function Shell({
  breadcrumbs,
  runningCount,
  loading,
  error,
  updatedAt,
  autoMs,
  onAutoChange,
  onRefresh,
  children,
}: {
  breadcrumbs: BreadcrumbItem[];
  runningCount?: number;
  loading: boolean;
  error: string | null;
  updatedAt: number | null;
  autoMs: AutoInterval;
  onAutoChange: (next: AutoInterval) => void;
  onRefresh: () => void;
  children: React.ReactNode;
}) {
  const { route } = useRouter();
  const [collapsed, setCollapsed] = useState(false);
  const [ageLabel, setAgeLabel] = useState("—");

  useEffect(() => {
    const update = () => {
      if (!updatedAt) {
        setAgeLabel("—");
        return;
      }
      const sec = Math.max(0, Math.round((Date.now() - updatedAt) / 1000));
      setAgeLabel(sec < 3 ? "just now" : `${sec}s ago`);
    };
    update();
    const id = window.setInterval(update, 1000);
    return () => window.clearInterval(id);
  }, [updatedAt]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.key === "r" || e.key === "R") {
        e.preventDefault();
        onRefresh();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onRefresh]);

  const navItems = [
    {
      label: "Dashboard",
      to: "/",
      active: route.name === "dashboard",
      icon: LayoutDashboard,
      badge: runningCount && runningCount > 0 ? runningCount : undefined,
    },
    {
      label: "Experiments",
      to: "/experiments",
      active: route.name === "experiments" || route.name === "experiment",
      icon: FlaskConical,
    },
    {
      label: "Runs",
      to: "/runs",
      active: route.name === "runs" || route.name === "run" || route.name === "compare" || route.name === "job",
      icon: ListChecks,
    },
    {
      label: "Machines",
      to: "/machines",
      active: route.name === "machines",
      icon: Cpu,
    },
  ];

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      <aside
        className={`flex shrink-0 flex-col border-r border-slate-800 bg-slate-950/90 transition-all ${
          collapsed ? "w-16" : "w-56"
        }`}
      >
        <div className="flex h-14 items-center justify-between border-b border-slate-800 px-3">
          <Link to="/" className="flex items-center gap-2 font-semibold tracking-tight text-white">
            <Activity className="h-5 w-5 shrink-0 text-sky-400" />
            {!collapsed && <span>sendit</span>}
          </Link>
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
          </button>
        </div>

        <nav className="flex-1 space-y-1 p-2">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <Link
                key={item.to}
                to={item.to}
                className={`flex items-center justify-between rounded-lg px-3 py-2 text-sm font-medium transition ${
                  item.active
                    ? "bg-sky-500/15 text-sky-300"
                    : "text-slate-400 hover:bg-slate-900 hover:text-slate-100"
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4 shrink-0" />
                  {!collapsed && <span>{item.label}</span>}
                </span>
                {!collapsed && item.badge !== undefined && (
                  <span className="rounded-full bg-sky-500/20 px-1.5 py-0.5 text-[11px] font-semibold text-sky-300 tabular-nums">
                    {item.badge}
                  </span>
                )}
              </Link>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="border-t border-slate-800 p-3 text-[11px] text-slate-500">
            Press <kbd className="rounded border border-slate-700 bg-slate-900 px-1 text-slate-300">R</kbd> to
            refresh snapshot
          </div>
        )}
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-4 border-b border-slate-800 bg-slate-950/90 px-5 backdrop-blur">
          <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-1.5 text-sm">
            {breadcrumbs.map((crumb, idx) => (
              <React.Fragment key={`${crumb.label}-${idx}`}>
                {idx > 0 && <ChevronRight className="h-3.5 w-3.5 shrink-0 text-slate-600" />}
                {crumb.to && idx < breadcrumbs.length - 1 ? (
                  <Link
                    to={crumb.to}
                    className="truncate text-slate-400 transition hover:text-slate-100"
                  >
                    {crumb.label}
                  </Link>
                ) : (
                  <span className="truncate font-medium text-slate-100">{crumb.label}</span>
                )}
              </React.Fragment>
            ))}
          </nav>

          <div className="flex shrink-0 items-center gap-2.5 text-xs">
            <span className="hidden text-slate-500 tabular-nums sm:inline">
              Updated {ageLabel}
            </span>

            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-medium text-slate-100 transition hover:border-sky-500 hover:text-sky-200"
              title="Refresh now (R)"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin text-sky-400" : ""}`} />
              Refresh
            </button>

            <label className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-slate-300">
              <span className="text-slate-500">Auto:</span>
              <select
                aria-label="Auto refresh interval"
                value={autoMs}
                onChange={(e) => onAutoChange(Number(e.target.value) as AutoInterval)}
                className="bg-transparent text-slate-100 focus:outline-none"
              >
                <option value={0} className="bg-slate-900">
                  Off
                </option>
                <option value={5000} className="bg-slate-900">
                  5s
                </option>
                <option value={15000} className="bg-slate-900">
                  15s
                </option>
                <option value={30000} className="bg-slate-900">
                  30s
                </option>
              </select>
            </label>

            <span
              className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-300"
              title="Strict read-only session (Power.READ)"
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              Read-only
            </span>
          </div>
        </header>

        {error && (
          <div
            role="alert"
            className="flex items-center justify-between gap-3 border-b border-rose-500/35 bg-rose-950/50 px-5 py-2.5 text-xs text-rose-200"
          >
            <div className="flex items-center gap-2">
              <WifiOff className="h-4 w-4 shrink-0 text-rose-400" />
              <span>Coordinator unreachable or returned an error: {error} — click Refresh to retry.</span>
            </div>
            <button
              type="button"
              onClick={onRefresh}
              className="rounded border border-rose-400/40 bg-rose-900/50 px-2 py-0.5 text-rose-100 hover:bg-rose-800/60"
            >
              Retry
            </button>
          </div>
        )}

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-5">{children}</main>
      </div>
    </div>
  );
}
