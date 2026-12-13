import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { errorMessage, get, post } from '../api/client';
import type { CameraActionResponse, CameraListResponse, LiveFrameMessage } from '../api/types';
import { Badge, SeverityBadge, toneForLevel } from '../components/Badge';
import { Card, CardTitle } from '../components/Card';
import { EmptyState } from '../components/EmptyState';
import { ErrorState } from '../components/ErrorState';
import { IconAlert, IconCamera, IconPlay, IconRefresh, IconStop } from '../components/icons';
import { PageHeader } from '../components/PageHeader';
import { Skeleton, Spinner } from '../components/Spinner';
import { useEventStream } from '../hooks/useEventStream';
import { useLiveStream } from '../hooks/useLiveStream';
import { usePolling } from '../hooks/usePolling';
import { formatConfidence, formatTimeOfDay } from '../lib/format';

const fetchCameras = () => get<CameraListResponse>('/api/v1/cameras');

/** Reads a numeric field out of an unstructured dict (e.g. analysis.metrics). */
function readNumber(dict: Record<string, unknown> | null, keys: string[]): number | null {
  if (!dict) return null;
  for (const key of keys) {
    const value = dict[key];
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  return null;
}

function readString(dict: Record<string, unknown> | null, keys: string[]): string | null {
  if (!dict) return null;
  for (const key of keys) {
    const value = dict[key];
    if (typeof value === 'string' && value) return value;
  }
  return null;
}

export function LiveMonitoring() {
  const cameras = usePolling<CameraListResponse>(fetchCameras, 10_000);
  const [selectedId, setSelectedId] = useState('');
  const live = useLiveStream(selectedId || null);
  const stream = useEventStream(100);

  const cameraList = useMemo(() => cameras.data?.cameras ?? [], [cameras.data]);
  const selectedCamera = cameraList.find((c) => c.id === selectedId) ?? null;

  useEffect(() => {
    if (!selectedId && cameraList.length > 0) {
      setSelectedId(cameraList[0].id);
    }
  }, [cameraList, selectedId]);

  const [actionPending, setActionPending] = useState<null | 'start' | 'stop'>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  async function handleAction(action: 'start' | 'stop') {
    if (!selectedId) return;
    setActionPending(action);
    setActionMessage(null);
    setActionError(null);
    try {
      const res = await post<CameraActionResponse>(
        `/api/v1/cameras/${encodeURIComponent(selectedId)}/${action}`,
      );
      setActionMessage(res.message);
      cameras.refresh();
      if (action === 'start') live.reconnect();
    } catch (err) {
      setActionError(errorMessage(err));
    } finally {
      setActionPending(null);
    }
  }

  const frame: LiveFrameMessage | null = live.frame;
  const analysis = frame?.analysis ?? null;
  const peopleCount = typeof analysis?.people_count === 'number' ? analysis.people_count : null;
  const streamFps = readNumber(analysis?.metrics ?? null, ['fps', 'processing_fps']);
  const crowdTotal = readNumber(analysis?.crowd ?? null, ['total_count', 'count', 'people_count']);
  const crowdLevel = readString(analysis?.crowd ?? null, ['overall_level', 'level']);
  const cameraEvents = stream.events.filter((e) => e.camera_id === selectedId).slice(0, 6);

  return (
    <div>
      <PageHeader
        title="Live Monitoring"
        description="Real-time stream, tracks and per-camera events."
        actions={
          <>
            <Badge tone={stream.connected ? 'ok' : 'danger'} dot pulse={stream.connected}>
              {stream.connected ? 'events: connected' : stream.attempts > 0 ? `events: disconnected (retrying, attempt ${stream.attempts})` : 'events: disconnected'}
            </Badge>
            <Badge tone={live.status === 'connected' ? 'ok' : live.status === 'connecting' ? 'warn' : 'neutral'} dot pulse={live.status === 'connected'}>
              video: {live.status}
            </Badge>
          </>
        }
      />

      {cameras.error && !cameras.data ? (
        <ErrorState error={cameras.error} onRetry={cameras.refresh} />
      ) : cameras.loading && !cameras.data ? (
        <Skeleton className="h-96 w-full" />
      ) : cameraList.length === 0 ? (
        <EmptyState
          title="No cameras yet — add one in Camera Management"
          description="Configure a camera and start it to watch its live stream here."
          icon={<IconCamera size={20} />}
          action={
            <Link to="/cameras" className="btn btn-primary">
              Open Camera Management
            </Link>
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
          <div className="space-y-4 xl:col-span-2">
            <Card pad={false} className="overflow-hidden">
              <div className="flex flex-wrap items-center gap-2 border-b border-edge px-4 py-3">
                <label htmlFor="camera-select" className="text-xs font-medium uppercase tracking-wide text-ink-dim">
                  Camera
                </label>
                <select
                  id="camera-select"
                  className="input max-w-xs"
                  value={selectedId}
                  onChange={(e) => setSelectedId(e.target.value)}
                >
                  {cameraList.map((camera) => (
                    <option key={camera.id} value={camera.id}>
                      {camera.name || camera.id} {camera.running ? '(running)' : '(stopped)'}
                    </option>
                  ))}
                </select>
                <div className="ml-auto flex items-center gap-2">
                  <button
                    type="button"
                    className="btn btn-ok"
                    onClick={() => handleAction('start')}
                    disabled={actionPending !== null || (selectedCamera?.running ?? false)}
                  >
                    {actionPending === 'start' ? <Spinner size={14} /> : <IconPlay size={14} />}
                    Start
                  </button>
                  <button
                    type="button"
                    className="btn btn-danger"
                    onClick={() => handleAction('stop')}
                    disabled={actionPending !== null || !(selectedCamera?.running ?? false)}
                  >
                    {actionPending === 'stop' ? <Spinner size={14} /> : <IconStop size={14} />}
                    Stop
                  </button>
                </div>
              </div>

              {(actionMessage || actionError) && (
                <div className={`px-4 py-2 text-xs ${actionError ? 'bg-red-500/10 text-red-300' : 'bg-emerald-500/10 text-emerald-300'}`}>
                  {actionError ?? actionMessage}
                </div>
              )}

              <div className="relative aspect-video w-full bg-black">
                {frame ? (
                  <>
                    <img
                      src={`data:image/jpeg;base64,${frame.image}`}
                      alt={`Live feed from ${frame.camera_id}`}
                      className="h-full w-full object-contain"
                    />
                    <div className="absolute left-3 top-3 flex gap-2">
                      <span className="tnum rounded-md border border-edge bg-canvas/80 px-2 py-1 text-xs text-ink backdrop-blur">
                        people: {peopleCount ?? '—'}
                      </span>
                      <span className="tnum rounded-md border border-edge bg-canvas/80 px-2 py-1 text-xs text-ink backdrop-blur">
                        fps: {streamFps !== null ? Math.round(streamFps * 10) / 10 : '—'}
                      </span>
                    </div>
                    <span className="tnum absolute bottom-3 right-3 rounded-md border border-edge bg-canvas/80 px-2 py-1 text-xs text-ink-dim backdrop-blur">
                      frame {frame.frame_id} · {formatTimeOfDay(frame.timestamp)}
                    </span>
                  </>
                ) : (
                  <div className="flex h-full flex-col items-center justify-center gap-3 p-6 text-center">
                    {live.status === 'idle' && (
                      <p className="text-sm text-ink-dim">Select a camera to view its live stream.</p>
                    )}
                    {live.status === 'connecting' && (
                      <>
                        <Spinner size={28} />
                        <p className="text-sm text-ink-dim">Connecting to stream…</p>
                        {live.errorMessage && <p className="text-xs text-ink-faint">{live.errorMessage}</p>}
                      </>
                    )}
                    {live.status === 'camera_not_running' && (
                      <>
                        <span className="text-warn">
                          <IconAlert size={26} />
                        </span>
                        <p className="text-sm font-medium text-ink">Camera not running — start it first</p>
                        <button type="button" className="btn btn-ok" onClick={() => handleAction('start')} disabled={actionPending !== null}>
                          {actionPending === 'start' ? <Spinner size={14} /> : <IconPlay size={14} />}
                          Start camera
                        </button>
                      </>
                    )}
                    {live.status === 'error' && (
                      <>
                        <span className="text-danger">
                          <IconAlert size={26} />
                        </span>
                        <p className="text-sm text-ink-dim">{live.errorMessage ?? 'Live stream error.'}</p>
                        <button type="button" className="btn" onClick={live.reconnect}>
                          <IconRefresh size={14} />
                          Retry
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>
            </Card>

            <Card>
              <CardTitle
                right={
                  crowdLevel ? (
                    <Badge tone={toneForLevel(crowdLevel)} caps>
                      crowd: {crowdLevel}
                    </Badge>
                  ) : undefined
                }
              >
                Stream analysis
              </CardTitle>
              {analysis ? (
                <>
                  <div className="mb-4 grid grid-cols-2 gap-4 sm:grid-cols-3">
                    <div>
                      <p className="text-xs text-ink-dim">People count</p>
                      <p className="tnum text-xl font-semibold text-ink">{peopleCount ?? '—'}</p>
                    </div>
                    <div>
                      <p className="text-xs text-ink-dim">FPS</p>
                      <p className="tnum text-xl font-semibold text-ink">
                        {streamFps !== null ? Math.round(streamFps * 10) / 10 : '—'}
                      </p>
                    </div>
                    <div>
                      <p className="text-xs text-ink-dim">Crowd total</p>
                      <p className="tnum text-xl font-semibold text-ink">{crowdTotal ?? '—'}</p>
                    </div>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="data-table min-w-[480px]">
                      <thead>
                        <tr>
                          <th>Track</th>
                          <th>Activity</th>
                          <th>Fall state</th>
                          <th>Confidence</th>
                        </tr>
                      </thead>
                      <tbody>
                        {analysis.tracks.length === 0 ? (
                          <tr>
                            <td colSpan={4} className="text-center text-ink-faint">
                              No tracks in the latest frame.
                            </td>
                          </tr>
                        ) : (
                          analysis.tracks.map((track) => (
                            <tr key={String(track.track_id)}>
                              <td className="tnum font-mono text-xs">#{String(track.track_id)}</td>
                              <td className="font-mono text-xs">{track.activity}</td>
                              <td>
                                {track.fall_state ? (
                                  <Badge tone={track.fall_state === 'none' ? 'neutral' : 'danger'} caps>
                                    {track.fall_state}
                                  </Badge>
                                ) : (
                                  <span className="text-ink-faint">—</span>
                                )}
                              </td>
                              <td className="tnum">{formatConfidence(track.confidence)}</td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <p className="py-6 text-center text-sm text-ink-faint">
                  No analysis yet — waiting for the first frame.
                </p>
              )}
            </Card>
          </div>

          <Card>
            <CardTitle
              right={
                <Badge tone={stream.connected ? 'ok' : 'danger'} dot pulse={stream.connected}>
                  {stream.connected ? 'connected' : 'disconnected'}
                </Badge>
              }
            >
              Events on this camera
            </CardTitle>
            {cameraEvents.length === 0 ? (
              <p className="py-6 text-center text-sm text-ink-faint">
                No events for this camera yet — they will appear here as they arrive.
              </p>
            ) : (
              <ul className="space-y-2">
                {cameraEvents.map((event) => (
                  <li
                    key={event.event_id}
                    className="animate-slide-in rounded-lg border border-edge bg-canvas/50 p-3"
                  >
                    <div className="flex items-center gap-2">
                      <SeverityBadge severity={event.severity} />
                      <span className="tnum ml-auto text-xs text-ink-faint">
                        {formatTimeOfDay(event.timestamp)}
                      </span>
                    </div>
                    <p className="mt-1.5 break-words font-mono text-xs text-ink">{event.event_type}</p>
                    {event.message && <p className="mt-1 text-xs text-ink-dim">{event.message}</p>}
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      )}
    </div>
  );
}
