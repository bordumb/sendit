import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

export type RouteMatch =
  | { name: "dashboard" }
  | { name: "experiments" }
  | { name: "experiment"; study: string }
  | { name: "runs" }
  | { name: "run"; runId: string }
  | { name: "compare"; runId: string }
  | { name: "job"; runId: string; jobKey: string }
  | { name: "machines" };

export function matchPath(pathname: string): RouteMatch {
  const clean = pathname.replace(/\/+$/, "") || "/";
  if (clean === "/") return { name: "dashboard" };
  if (clean === "/experiments") return { name: "experiments" };
  if (clean === "/runs") return { name: "runs" };
  if (clean === "/machines") return { name: "machines" };

  const expMatch = clean.match(/^\/experiments\/([^/]+)$/);
  if (expMatch) return { name: "experiment", study: decodeURIComponent(expMatch[1]) };

  const jobMatch = clean.match(/^\/runs\/([^/]+)\/jobs\/(.+)$/);
  if (jobMatch) {
    return {
      name: "job",
      runId: decodeURIComponent(jobMatch[1]),
      jobKey: decodeURIComponent(jobMatch[2]),
    };
  }

  const compareMatch = clean.match(/^\/runs\/([^/]+)\/compare$/);
  if (compareMatch) return { name: "compare", runId: decodeURIComponent(compareMatch[1]) };

  const runMatch = clean.match(/^\/runs\/([^/]+)$/);
  if (runMatch) return { name: "run", runId: decodeURIComponent(runMatch[1]) };

  return { name: "dashboard" };
}

interface RouterValue {
  pathname: string;
  search: string;
  route: RouteMatch;
  params: URLSearchParams;
  navigate: (to: string, opts?: { replace?: boolean }) => void;
  setQuery: (patch: Record<string, string | null | undefined>, opts?: { replace?: boolean }) => void;
}

const RouterContext = createContext<RouterValue | null>(null);

export function RouterProvider({ children }: { children: React.ReactNode }) {
  const [loc, setLoc] = useState(() => ({
    pathname: window.location.pathname || "/",
    search: window.location.search || "",
  }));

  useEffect(() => {
    const onPop = () => {
      setLoc({
        pathname: window.location.pathname || "/",
        search: window.location.search || "",
      });
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const navigate = useCallback((to: string, opts?: { replace?: boolean }) => {
    const url = new URL(to, window.location.origin);
    const nextPath = url.pathname || "/";
    const nextSearch = url.search || "";
    if (opts?.replace) {
      window.history.replaceState(null, "", nextPath + nextSearch);
    } else {
      window.history.pushState(null, "", nextPath + nextSearch);
    }
    setLoc({ pathname: nextPath, search: nextSearch });
  }, []);

  const setQuery = useCallback(
    (patch: Record<string, string | null | undefined>, opts?: { replace?: boolean }) => {
      const next = new URLSearchParams(window.location.search);
      for (const [key, val] of Object.entries(patch)) {
        if (val === null || val === undefined || val === "") {
          next.delete(key);
        } else {
          next.set(key, val);
        }
      }
      const qs = next.toString();
      const target = (window.location.pathname || "/") + (qs ? `?${qs}` : "");
      if (opts?.replace ?? true) {
        window.history.replaceState(null, "", target);
      } else {
        window.history.pushState(null, "", target);
      }
      setLoc({ pathname: window.location.pathname || "/", search: qs ? `?${qs}` : "" });
    },
    []
  );

  const value = useMemo<RouterValue>(
    () => ({
      pathname: loc.pathname,
      search: loc.search,
      route: matchPath(loc.pathname),
      params: new URLSearchParams(loc.search),
      navigate,
      setQuery,
    }),
    [loc.pathname, loc.search, navigate, setQuery]
  );

  return <RouterContext.Provider value={value}>{children}</RouterContext.Provider>;
}

export function useRouter(): RouterValue {
  const ctx = useContext(RouterContext);
  if (!ctx) throw new Error("useRouter must be used inside RouterProvider");
  return ctx;
}

export function Link({
  to,
  className,
  children,
  onClick,
}: {
  to: string;
  className?: string;
  children: React.ReactNode;
  onClick?: (e: React.MouseEvent<HTMLAnchorElement>) => void;
}) {
  const { navigate } = useRouter();
  return (
    <a
      href={to}
      className={className}
      onClick={(e) => {
        onClick?.(e);
        if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
          return;
        }
        e.preventDefault();
        navigate(to);
      }}
    >
      {children}
    </a>
  );
}
