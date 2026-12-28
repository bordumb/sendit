import { useCallback, useEffect, useRef, useState } from "react";

export type AutoInterval = 0 | 5000 | 15000 | 30000;

export interface SnapshotState<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
  updatedAt: number | null;
  refresh: () => void;
}

/**
 * Manual-refresh-first snapshot hook with AbortController cancellation.
 * Preserves last good `data` when a refresh fails so the screen never blanks out.
 */
export function useSnapshot<T>(
  loader: (signal: AbortSignal) => Promise<T>,
  deps: readonly unknown[],
  options?: { autoMs?: AutoInterval; refreshSignal?: number }
): SnapshotState<T> {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [updatedAt, setUpdatedAt] = useState<number | null>(null);
  const [tick, setTick] = useState(0);
  const abortRef = useRef<AbortController | null>(null);

  const refresh = useCallback(() => {
    setTick((n) => n + 1);
  }, []);

  useEffect(() => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);

    loader(controller.signal)
      .then((value) => {
        if (controller.signal.aborted) return;
        setData(value);
        setError(null);
        setUpdatedAt(Date.now());
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        const msg = err instanceof Error ? err.message : String(err);
        setError(msg);
        setLoading(false);
      });

    return () => {
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick, options?.refreshSignal ?? 0]);

  const autoMs = options?.autoMs ?? 0;
  useEffect(() => {
    if (!autoMs) return;
    const id = window.setInterval(() => {
      if (!document.hidden) {
        setTick((n) => n + 1);
      }
    }, autoMs);
    return () => window.clearInterval(id);
  }, [autoMs]);

  return { data, loading, error, updatedAt, refresh };
}
