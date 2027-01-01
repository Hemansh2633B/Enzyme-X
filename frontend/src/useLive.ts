import { useCallback, useEffect, useRef, useState } from "react";
import { useFetch, type FetchState } from "./useApi";

export interface LiveState<T> extends FetchState<T> {
  /** Polling is paused (the last payload stays on screen). */
  paused: boolean;
  setPaused: (paused: boolean) => void;
  /** Milliseconds between polls; `0` means "only when asked". */
  intervalMs: number;
  setIntervalMs: (intervalMs: number) => void;
  /** Seconds since the payload on screen was read. */
  ageSeconds: number;
  /** True when the payload is older than two poll intervals. */
  stale: boolean;
  refresh: () => void;
}

/**
 * `useFetch` plus a poll loop, for boards an operator watches while a run is executing.
 *
 * Rules that keep it honest:
 * - the last good payload stays visible while a refresh fails, and `error` says the data is old;
 * - nothing polls in a hidden tab (`document.hidden`), so a dashboard left open overnight does not
 *   hammer the API;
 * - a manual refresh resets the clock, so "as of" never claims freshness it does not have.
 */
export function useLive<T>(
  path: string | null,
  deps: unknown[] = [],
  options: { intervalMs?: number } = {},
): LiveState<T> {
  const fetch = useFetch<T>(path, deps);
  const [intervalMs, setIntervalMs] = useState(options.intervalMs ?? 10_000);
  const [paused, setPaused] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const reload = useRef(fetch.reload);
  reload.current = fetch.reload;

  // The age ticker runs once a second even when polling is off, so "as of" keeps counting up.
  useEffect(() => {
    const ticker = window.setInterval(() => setNow(Date.now()), 1_000);
    return () => window.clearInterval(ticker);
  }, []);

  useEffect(() => {
    if (paused || intervalMs <= 0 || !path) return undefined;
    const timer = window.setInterval(() => {
      if (!document.hidden) reload.current();
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [paused, intervalMs, path]);

  const setIntervalSafely = useCallback((next: number) => {
    setIntervalMs(next);
    if (next <= 0) setPaused(true);
  }, []);

  const ageSeconds = fetch.asOf ? Math.max(0, Math.round((now - fetch.asOf.getTime()) / 1000)) : 0;
  const stale = Boolean(fetch.asOf) && intervalMs > 0 && ageSeconds * 1000 > intervalMs * 2;

  return {
    ...fetch,
    paused,
    setPaused,
    intervalMs,
    setIntervalMs: setIntervalSafely,
    ageSeconds,
    stale,
    refresh: fetch.reload,
  };
}
