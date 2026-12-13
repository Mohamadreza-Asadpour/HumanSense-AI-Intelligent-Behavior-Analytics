import { useCallback, useEffect, useRef, useState } from 'react';
import type { EventItem } from '../api/types';

export interface EventStreamResult {
  /** Newest event first. Backlog events arrive on connect, then live ones. */
  events: EventItem[];
  connected: boolean;
  /** Consecutive failed reconnect attempts (0 while connected). */
  attempts: number;
  clearEvents: () => void;
}

const BASE_DELAY_MS = 1_000;
const MAX_DELAY_MS = 10_000;

function eventsWebSocketUrl(): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/events`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

/**
 * WebSocket subscription to `/ws/events` with automatic reconnect
 * (exponential backoff, capped at 10s). Heartbeat frames are consumed
 * silently; EventOut payloads are prepended to `events` (deduplicated by
 * `event_id`, capped at `maxEvents`).
 */
export function useEventStream(maxEvents = 200): EventStreamResult {
  const [events, setEvents] = useState<EventItem[]>([]);
  const [connected, setConnected] = useState(false);
  const [attempts, setAttempts] = useState(0);

  const socketRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<number | null>(null);
  const attemptRef = useRef(0);
  const disposedRef = useRef(false);

  useEffect(() => {
    disposedRef.current = false;

    const scheduleReconnect = () => {
      if (disposedRef.current || timerRef.current !== null) return;
      const delay = Math.min(MAX_DELAY_MS, BASE_DELAY_MS * 2 ** attemptRef.current);
      attemptRef.current += 1;
      setAttempts(attemptRef.current);
      timerRef.current = window.setTimeout(() => {
        timerRef.current = null;
        connect();
      }, delay);
    };

    const connect = () => {
      if (disposedRef.current) return;
      let socket: WebSocket;
      try {
        socket = new WebSocket(eventsWebSocketUrl());
      } catch {
        scheduleReconnect();
        return;
      }
      socketRef.current = socket;

      socket.onopen = () => {
        if (disposedRef.current) {
          socket.close();
          return;
        }
        attemptRef.current = 0;
        setAttempts(0);
        setConnected(true);
      };

      socket.onmessage = (raw: MessageEvent<string>) => {
        let parsed: unknown;
        try {
          parsed = JSON.parse(raw.data);
        } catch {
          return;
        }
        if (!isRecord(parsed)) return;
        if (parsed.type === 'heartbeat') return;
        if (typeof parsed.event_id !== 'string') return;
        const event = parsed as unknown as EventItem;
        setEvents((prev) => {
          if (prev.some((e) => e.event_id === event.event_id)) return prev;
          return [event, ...prev].slice(0, maxEvents);
        });
      };

      socket.onclose = () => {
        if (socketRef.current === socket) socketRef.current = null;
        if (disposedRef.current) return;
        setConnected(false);
        scheduleReconnect();
      };
    };

    connect();

    return () => {
      disposedRef.current = true;
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      const socket = socketRef.current;
      socketRef.current = null;
      if (socket && socket.readyState <= WebSocket.OPEN) socket.close();
      setConnected(false);
    };
  }, [maxEvents]);

  const clearEvents = useCallback(() => setEvents([]), []);

  return { events, connected, attempts, clearEvents };
}
