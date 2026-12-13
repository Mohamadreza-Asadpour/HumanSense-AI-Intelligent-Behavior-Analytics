import { useEffect, useMemo, useState } from 'react';
import { get } from '../api/client';
import type { EventItem, EventListResponse } from '../api/types';
import { EventTypeBadge, SeverityBadge } from '../components/Badge';
import { Card } from '../components/Card';
import { EmptyState } from '../components/EmptyState';
import { ErrorState } from '../components/ErrorState';
import { IconChevronLeft, IconChevronRight, IconEvents, IconX } from '../components/icons';
import { PageHeader } from '../components/PageHeader';
import { Skeleton } from '../components/Spinner';
import { useEventStream } from '../hooks/useEventStream';
import { usePolling } from '../hooks/usePolling';
import { formatConfidence, formatDateTime, formatTimeOfDay } from '../lib/format';

const PAGE_SIZE = 25;

const EVENT_TYPES = [
  'person_detected',
  'person_entered_zone',
  'person_exited_zone',
  'fall_suspected',
  'fall_confirmed',
  'activity_changed',
  'unusual_movement',
  'sudden_motion',
  'prolonged_inactivity',
  'unexpected_activity_transition',
  'crowd_threshold_exceeded',
  'stream_disconnected',
  'stream_reconnected',
] as const;

const SEVERITIES = ['info', 'low', 'medium', 'high', 'critical'] as const;

/** Debounce a changing value (for the camera filter text input). */
function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), delayMs);
    return () => window.clearTimeout(timer);
  }, [value, delayMs]);
  return debounced;
}

interface Filters {
  eventType: string;
  severity: string;
  camera: string;
}

function matchesFilters(event: EventItem, filters: Filters): boolean {
  if (filters.eventType && event.event_type !== filters.eventType) return false;
  if (filters.severity && event.severity !== filters.severity) return false;
  if (filters.camera && !event.camera_id.toLowerCase().includes(filters.camera.toLowerCase())) {
    return false;
  }
  return true;
}

export function Events() {
  const [eventType, setEventType] = useState('');
  const [severity, setSeverity] = useState('');
  const [cameraInput, setCameraInput] = useState('');
  const camera = useDebouncedValue(cameraInput, 400);
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<EventItem | null>(null);

  const filters: Filters = { eventType, severity, camera };
  const queryKey = `${eventType}|${severity}|${camera}|${offset}`;

  const events = usePolling<EventListResponse>(
    () => {
      const params = new URLSearchParams();
      if (eventType) params.set('event_type', eventType);
      if (severity) params.set('severity', severity);
      if (camera.trim()) params.set('camera_id', camera.trim());
      params.set('limit', String(PAGE_SIZE));
      params.set('offset', String(offset));
      return get<EventListResponse>(`/api/v1/events?${params.toString()}`);
    },
    5_000,
    queryKey,
  );

  const stream = useEventStream(100);

  useEffect(() => {
    setOffset(0);
  }, [eventType, severity, camera]);

  const fetched = events.data?.events ?? [];
  const fetchedIds = useMemo(() => new Set(fetched.map((e) => e.event_id)), [fetched]);

  const liveMatching = useMemo(
    () => stream.events.filter((e) => matchesFilters(e, filters) && !fetchedIds.has(e.event_id)).slice(0, 10),
    [stream.events, fetchedIds, eventType, severity, camera],
  );

  const rows = [...liveMatching, ...fetched];
  const total = events.data?.total ?? 0;
  const pageStart = offset + 1;
  const pageEnd = offset + fetched.length;
  const hasPrev = offset > 0;
  const hasNext = offset + PAGE_SIZE < total;

  useEffect(() => {
    if (!selected) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setSelected(null);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selected]);

  return (
    <div>
      <PageHeader
        title="Events"
        description="Detection, fall and stream events across all cameras."
        actions={
          <span className="tnum text-xs text-ink-dim">
            {liveMatching.length > 0 && `${liveMatching.length} live · `}
            {total} stored
          </span>
        }
      />

      <Card className="mb-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div>
            <label htmlFor="event-type" className="label">
              Event type
            </label>
            <select id="event-type" className="input" value={eventType} onChange={(e) => setEventType(e.target.value)}>
              <option value="">All types</option>
              {EVENT_TYPES.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="event-severity" className="label">
              Severity
            </label>
            <select id="event-severity" className="input" value={severity} onChange={(e) => setSeverity(e.target.value)}>
              <option value="">All severities</option>
              {SEVERITIES.map((sev) => (
                <option key={sev} value={sev}>
                  {sev}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="event-camera" className="label">
              Camera
            </label>
            <input
              id="event-camera"
              className="input"
              placeholder="camera id contains…"
              value={cameraInput}
              onChange={(e) => setCameraInput(e.target.value)}
            />
          </div>
        </div>
      </Card>

      <Card pad={false}>
        <div className="flex items-center justify-between gap-3 border-b border-edge px-5 py-4">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-ink-dim">Event log</h2>
        </div>

        {events.error && !events.data ? (
          <div className="p-5">
            <ErrorState error={events.error} onRetry={events.refresh} />
          </div>
        ) : events.loading && !events.data ? (
          <div className="space-y-2 p-5">
            {Array.from({ length: 6 }, (_, i) => (
              <Skeleton key={i} className="h-10 w-full" />
            ))}
          </div>
        ) : rows.length === 0 ? (
          <div className="p-5">
            <EmptyState
              title="No events match the current filters"
              description="Events appear here once cameras detect people, falls or stream changes."
              icon={<IconEvents size={20} />}
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="data-table min-w-[860px]">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Type</th>
                  <th>Severity</th>
                  <th>Camera</th>
                  <th>Track</th>
                  <th>Confidence</th>
                  <th>Message</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((event) => (
                  <tr
                    key={event.event_id}
                    onClick={() => setSelected(event)}
                    className="cursor-pointer hover:bg-panel-hover"
                  >
                    <td className="tnum whitespace-nowrap text-xs text-ink-dim">
                      {formatDateTime(event.timestamp)}
                    </td>
                    <td>
                      <EventTypeBadge eventType={event.event_type} />
                    </td>
                    <td>
                      <SeverityBadge severity={event.severity} />
                    </td>
                    <td className="font-mono text-xs">{event.camera_id}</td>
                    <td className="tnum text-xs">{event.track_id !== null ? `#${String(event.track_id)}` : '—'}</td>
                    <td className="tnum text-xs">{formatConfidence(event.confidence)}</td>
                    <td className="max-w-xs truncate text-xs text-ink-dim" title={event.message}>
                      {event.message || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="flex items-center justify-between gap-3 border-t border-edge px-5 py-3">
          <p className="tnum text-xs text-ink-dim">
            {fetched.length > 0 ? `Showing ${pageStart}–${pageEnd} of ${total}` : `0 of ${total}`}
            {liveMatching.length > 0 ? ` (+${liveMatching.length} live)` : ''}
          </p>
          <div className="flex items-center gap-2">
            <button
              type="button"
              className="btn"
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
              disabled={!hasPrev}
            >
              <IconChevronLeft size={14} />
              Prev
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => setOffset(offset + PAGE_SIZE)}
              disabled={!hasNext}
            >
              Next
              <IconChevronRight size={14} />
            </button>
          </div>
        </div>
      </Card>

      {selected && (
        <>
          <div className="fixed inset-0 z-40 bg-black/60" onClick={() => setSelected(null)} aria-hidden="true" />
          <aside className="fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col border-l border-edge bg-panel shadow-2xl">
            <div className="flex items-center justify-between border-b border-edge px-5 py-4">
              <h2 className="text-sm font-semibold text-ink">Event detail</h2>
              <button
                type="button"
                className="rounded-lg p-1.5 text-ink-dim hover:bg-panel-hover hover:text-ink"
                onClick={() => setSelected(null)}
                aria-label="Close event detail"
              >
                <IconX size={18} />
              </button>
            </div>
            <div className="flex-1 space-y-4 overflow-y-auto p-5">
              <div className="flex flex-wrap items-center gap-2">
                <EventTypeBadge eventType={selected.event_type} />
                <SeverityBadge severity={selected.severity} />
                <span className="tnum text-xs text-ink-faint">{formatTimeOfDay(selected.timestamp)}</span>
              </div>
              <dl className="space-y-2 text-sm">
                <div className="flex justify-between gap-3">
                  <dt className="text-ink-dim">Event ID</dt>
                  <dd className="break-all font-mono text-xs text-ink">{selected.event_id}</dd>
                </div>
                <div className="flex justify-between gap-3">
                  <dt className="text-ink-dim">Camera</dt>
                  <dd className="font-mono text-xs text-ink">{selected.camera_id}</dd>
                </div>
                <div className="flex justify-between gap-3">
                  <dt className="text-ink-dim">Track</dt>
                  <dd className="tnum text-ink">{selected.track_id !== null ? `#${String(selected.track_id)}` : '—'}</dd>
                </div>
                <div className="flex justify-between gap-3">
                  <dt className="text-ink-dim">Confidence</dt>
                  <dd className="tnum text-ink">{formatConfidence(selected.confidence)}</dd>
                </div>
                <div className="flex justify-between gap-3">
                  <dt className="text-ink-dim">Timestamp</dt>
                  <dd className="tnum text-xs text-ink">{selected.timestamp}</dd>
                </div>
                <div className="flex justify-between gap-3">
                  <dt className="text-ink-dim">Snapshot</dt>
                  <dd className="break-all font-mono text-xs text-ink">{selected.snapshot_path ?? '—'}</dd>
                </div>
              </dl>
              {selected.message && (
                <div>
                  <p className="label">Message</p>
                  <p className="rounded-lg border border-edge bg-canvas/50 p-3 text-sm text-ink">{selected.message}</p>
                </div>
              )}
              <div>
                <p className="label">Metadata</p>
                <pre className="max-h-72 overflow-auto rounded-lg border border-edge bg-canvas/50 p-3 font-mono text-xs leading-relaxed text-ink-dim">
                  {JSON.stringify(selected.metadata ?? {}, null, 2)}
                </pre>
              </div>
            </div>
          </aside>
        </>
      )}
    </div>
  );
}
