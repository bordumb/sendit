import React, { Component, useCallback, useMemo, useRef, useState } from "react";
import { Shell, type BreadcrumbItem } from "./components/Shell";
import type { AutoInterval } from "./hooks/useSnapshot";
import { DashboardPage, type PageTelemetry } from "./pages/DashboardPage";
import { ExperimentDetailPage } from "./pages/ExperimentDetailPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { JobDetailPage } from "./pages/JobDetailPage";
import { MachinesPage } from "./pages/MachinesPage";
import { RunComparePage } from "./pages/RunComparePage";
import { RunPage } from "./pages/RunPage";
import { RunsPage } from "./pages/RunsPage";
import { RouterProvider, useRouter } from "./router/router";

class PageErrorBoundary extends Component<
  { resetKey: string; children: React.ReactNode },
  { message: string | null }
> {
  state: { message: string | null } = { message: null };

  static getDerivedStateFromError(error: unknown) {
    return { message: error instanceof Error ? error.message : String(error) };
  }

  componentDidUpdate(prevProps: { resetKey: string }) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.message !== null) {
      this.setState({ message: null });
    }
  }

  render() {
    if (this.state.message) {
      return (
        <div className="mx-auto mt-10 max-w-xl rounded-xl border border-rose-500/40 bg-rose-950/30 p-6 text-sm text-rose-200">
          <div className="font-semibold">Unable to render this view</div>
          <p className="mt-1 text-xs text-rose-300/90">{this.state.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ message: null })}
            className="mt-4 rounded-md border border-rose-400/40 bg-rose-900/40 px-3 py-1.5 text-xs text-rose-100 hover:bg-rose-800/50"
          >
            Try again
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

function AppShell() {
  const { route } = useRouter();
  const [autoMs, setAutoMs] = useState<AutoInterval>(0);
  const [refreshSignal, setRefreshSignal] = useState(0);
  const [studyByRun, setStudyByRun] = useState<Record<string, string>>({});
  const [meta, setMeta] = useState<PageTelemetry>({
    loading: false,
    error: null,
    updatedAt: null,
  });
  const lastMetaRef = useRef<PageTelemetry>(meta);

  const onMeta = useCallback((next: PageTelemetry) => {
    const prev = lastMetaRef.current;
    if (
      prev.loading === next.loading &&
      prev.error === next.error &&
      prev.updatedAt === next.updatedAt &&
      prev.runningCount === next.runningCount
    ) {
      return;
    }
    lastMetaRef.current = next;
    queueMicrotask(() => setMeta(next));
  }, []);

  const rememberStudy = useCallback((runId: string, study: string) => {
    setStudyByRun((prev) => (prev[runId] === study ? prev : { ...prev, [runId]: study }));
  }, []);

  const handleRefresh = useCallback(() => {
    setRefreshSignal((n) => n + 1);
  }, []);

  const breadcrumbs = useMemo<BreadcrumbItem[]>(() => {
    switch (route.name) {
      case "dashboard":
        return [{ label: "Dashboard", to: "/" }];
      case "experiments":
        return [{ label: "Experiments", to: "/experiments" }];
      case "experiment":
        return [
          { label: "Experiments", to: "/experiments" },
          { label: route.study },
        ];
      case "runs":
        return [{ label: "Runs", to: "/runs" }];
      case "run": {
        const study = studyByRun[route.runId];
        return study
          ? [
              { label: "Experiments", to: "/experiments" },
              { label: study, to: `/experiments/${encodeURIComponent(study)}` },
              { label: route.runId },
            ]
          : [
              { label: "Runs", to: "/runs" },
              { label: route.runId },
            ];
      }
      case "compare": {
        const study = studyByRun[route.runId];
        const base: BreadcrumbItem[] = study
          ? [
              { label: "Experiments", to: "/experiments" },
              { label: study, to: `/experiments/${encodeURIComponent(study)}` },
            ]
          : [{ label: "Runs", to: "/runs" }];
        return [
          ...base,
          { label: route.runId, to: `/runs/${encodeURIComponent(route.runId)}` },
          { label: "Compare" },
        ];
      }
      case "job": {
        const study = studyByRun[route.runId];
        const base: BreadcrumbItem[] = study
          ? [
              { label: "Experiments", to: "/experiments" },
              { label: study, to: `/experiments/${encodeURIComponent(study)}` },
            ]
          : [{ label: "Runs", to: "/runs" }];
        return [
          ...base,
          { label: route.runId, to: `/runs/${encodeURIComponent(route.runId)}` },
          { label: route.jobKey },
        ];
      }
      case "machines":
        return [{ label: "Machines", to: "/machines" }];
    }
  }, [route, studyByRun]);

  return (
    <Shell
      breadcrumbs={breadcrumbs}
      runningCount={meta.runningCount}
      loading={meta.loading}
      error={meta.error}
      updatedAt={meta.updatedAt}
      autoMs={autoMs}
      onAutoChange={setAutoMs}
      onRefresh={handleRefresh}
    >
      <PageErrorBoundary resetKey={`${route.name}:${refreshSignal}`}>
        {route.name === "dashboard" && (
          <DashboardPage autoMs={autoMs} refreshSignal={refreshSignal} onMeta={onMeta} />
        )}
        {route.name === "experiments" && (
          <ExperimentsPage autoMs={autoMs} refreshSignal={refreshSignal} onMeta={onMeta} />
        )}
        {route.name === "experiment" && (
          <ExperimentDetailPage
            study={route.study}
            autoMs={autoMs}
            refreshSignal={refreshSignal}
            onMeta={onMeta}
          />
        )}
        {route.name === "runs" && (
          <RunsPage autoMs={autoMs} refreshSignal={refreshSignal} onMeta={onMeta} />
        )}
        {route.name === "run" && (
          <RunPage
            runId={route.runId}
            autoMs={autoMs}
            refreshSignal={refreshSignal}
            onMeta={onMeta}
            onRunLoaded={(s) => rememberStudy(route.runId, s)}
          />
        )}
        {route.name === "compare" && (
          <RunComparePage
            runId={route.runId}
            autoMs={autoMs}
            refreshSignal={refreshSignal}
            onMeta={onMeta}
            onRunLoaded={(s) => rememberStudy(route.runId, s)}
          />
        )}
        {route.name === "job" && (
          <JobDetailPage
            runId={route.runId}
            jobKey={route.jobKey}
            autoMs={autoMs}
            refreshSignal={refreshSignal}
            onMeta={onMeta}
            onRunLoaded={(s) => rememberStudy(route.runId, s)}
          />
        )}
        {route.name === "machines" && (
          <MachinesPage autoMs={autoMs} refreshSignal={refreshSignal} onMeta={onMeta} />
        )}
      </PageErrorBoundary>
    </Shell>
  );
}

export function App() {
  return (
    <RouterProvider>
      <AppShell />
    </RouterProvider>
  );
}
