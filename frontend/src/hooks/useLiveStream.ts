import { useCallback, useEffect, useState } from 'react';
import type { LiveFrameMessage } from '../api/types';

export type LiveStreamStatus =
  | 'idle'
  | 'connecting'
  | 'connected'
  | 'camera_not_running'
  | 'error';

export interface LiveStreamResult {
  status: LiveStreamStatus;
  /** Most recent frame message (frames replace each other). */
  frame: LiveFrameMessage | null;
  lastFrameAt: number | null;
  errorMessage: string | null;
  /** Force a fresh connection attempt. */
  reconnect: () => void;
}

const BASE_DELAY_MS = 1_000;
const MAX_DELAY_MS = 10_000;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

/**
 * WebSocket subscription to `/ws/live?camera=<id>`. Keeps only the latest
 * frame. On close code 4404 (camera not running) it stops retrying and
 * reports `camera_not_running`; any other close is retried with exponential
 * backoff (max 10s) while the camera stays selected.
 */
export function useLiveStream(cameraId: string | null): LiveStreamResult {
  const [status, setStatus] = useState<LiveStreamStatus>(cameraId ? 'connecting' : 'idle');
  const [frame, setFrame] = useState<LiveFrameMessage | null>(null);
  const [lastFrameAt, setLastFrameAt] = useState<number | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    setFrame(null);
    setLastFrameAt(null);
    setErrorMessage(null);

    if (!cameraId) {
      setStatus('idle');
      return;
    }

    let disposed = false;
    let socket: WebSocket | null = null;
    let retryTimer: number | null = null;
    let attempts = 0;
    setStatus('connecting');

    const scheduleRetry = () => {
      if (disposed || retryTimer !== null) return;
      const delay = Math.min(MAX_DELAY_MS, BASE_DELAY_MS * 2 ** attempts);
      attempts += 1;
      retryTimer = window.setTimeout(() => {
        retryTimer = null;
        open();
      }, delay);
    };

    const open = () => {
      if (disposed) return;
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = `${proto}//${window.location.host}/ws/live?camera=${encodeURIComponent(cameraId)}`;
      try {
        socket = new WebSocket(url);
      } catch {
        scheduleRetry();
        return;
      }

      socket.onopen = () => {
        if (disposed) return;
        attempts = 0;
        setStatus('connected');
      };

      socket.onmessage = (raw: MessageEvent<string>) => {
        if (disposed) return;
        let parsed: unknown;
        try {
          parsed = JSON.parse(raw.data);
        } catch {
          return;
        }
        if (!isRecord(parsed) || typeof parsed.type !== 'string') return;

        switch (parsed.type) {
          case 'connected':
            setStatus('connected');
            break;
          case 'heartbeat':
            break;
          case 'frame': {
            const message = parsed as unknown as LiveFrameMessage;
            setFrame(message);
            setLastFrameAt(Date.now());
            setStatus('connected');
            break;
          }
          case 'error':
            setErrorMessage(
              typeof parsed.message === 'string' && parsed.message
                ? parsed.message
                : 'Live stream error reported by the backend',
            );
            break;
          default:
            break;
        }
      };

      socket.onclose = (ev: CloseEvent) => {
        if (disposed) return;
        if (ev.code === 4404) {
          setStatus('camera_not_running');
          return;
        }
        setStatus('connecting');
        scheduleRetry();
      };
    };

    open();

    return () => {
      disposed = true;
      if (retryTimer !== null) {
        window.clearTimeout(retryTimer);
        retryTimer = null;
      }
      if (socket && socket.readyState <= WebSocket.OPEN) socket.close();
      socket = null;
    };
  }, [cameraId, nonce]);

  const reconnect = useCallback(() => setNonce((n) => n + 1), []);

  return { status, frame, lastFrameAt, errorMessage, reconnect };
}
