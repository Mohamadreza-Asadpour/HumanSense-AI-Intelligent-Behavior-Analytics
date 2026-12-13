import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError } from '../api/client';

export interface PollingResult<T> {
  data: T | null;
  error: ApiError | null;
  /** True until the first fetch attempt settles. */
  loading: boolean;
  lastUpdated: number | null;
  /** Trigger an immediate refetch (resets the interval phase). */
  refresh: () => void;
}

/**
 * Generic polling hook. Fetches immediately on mount (and whenever `key`
 * changes), then every `intervalMs` (pass null to disable the interval).
 * The latest successful payload is kept while a later poll fails, so pages
 * can keep rendering real data; `error` reports the failure for retry UI.
 */
export function usePolling<T>(
  fetcher: () => Promise<T>,
  intervalMs: number | null = 5000,
  key = '',
): PollingResult<T> {
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;

  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);
  const [lastUpdated, setLastUpdated] = useState<number | null>(null);
  const [tick, setTick] = useState(0);

  const inFlightRef = useRef(false);
  const mountedRef = useRef(true);
  const prevKeyRef = useRef(key);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const run = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const result = await fetcherRef.current();
      if (!mountedRef.current) return;
      setData(result);
      setError(null);
      setLastUpdated(Date.now());
    } catch (err) {
      if (!mountedRef.current) return;
      setError(
        err instanceof ApiError ? err : new ApiError(String(err), 0, null),
      );
    } finally {
      inFlightRef.current = false;
      if (mountedRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    // When the key changes (filters, page, selected camera...) reset to the
    // loading state so the UI never shows data from the previous key.
    if (prevKeyRef.current !== key) {
      prevKeyRef.current = key;
      setData(null);
      setError(null);
      setLoading(true);
    }
    void run();
  }, [run, tick, key]);

  useEffect(() => {
    if (intervalMs === null) return;
    const id = window.setInterval(() => {
      void run();
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [intervalMs, run]);

  const refresh = useCallback(() => setTick((t) => t + 1), []);

  return { data, error, loading, lastUpdated, refresh };
}
