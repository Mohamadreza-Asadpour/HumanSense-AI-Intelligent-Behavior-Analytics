import { useRef, useState } from 'react';
import type { ChangeEvent, FormEvent } from 'react';
import { del, errorMessage, get, post, upload } from '../api/client';
import type {
  CameraActionResponse,
  CameraCreatePayload,
  CameraListResponse,
  VideoItem,
  VideoListResponse,
} from '../api/types';
import { Badge } from '../components/Badge';
import { Card, CardTitle } from '../components/Card';
import { EmptyState } from '../components/EmptyState';
import { ErrorState } from '../components/ErrorState';
import {
  IconCamera,
  IconDevice,
  IconFilm,
  IconPlay,
  IconPlus,
  IconStop,
  IconTrash,
  IconUpload,
  IconWifi,
  IconX,
} from '../components/icons';
import { PageHeader } from '../components/PageHeader';
import { Skeleton, Spinner } from '../components/Spinner';
import { usePolling } from '../hooks/usePolling';
import { formatBytes, formatDateTime, formatNumber, formatSeconds } from '../lib/format';

const fetchCameras = () => get<CameraListResponse>('/api/v1/cameras');
const fetchVideos = () => get<VideoListResponse>('/api/v1/videos');

const VIDEO_STATUS_TONES: Record<VideoItem['status'], 'neutral' | 'accent' | 'ok' | 'danger'> = {
  uploaded: 'neutral',
  processing: 'accent',
  processed: 'ok',
  failed: 'danger',
};

function SourceTypeIcon({ sourceType }: { sourceType: string }) {
  const normalized = sourceType.toLowerCase();
  if (normalized.includes('rtsp') || normalized.includes('network') || normalized.includes('stream')) {
    return <IconWifi size={16} />;
  }
  if (normalized.includes('file') || normalized.includes('video')) {
    return <IconFilm size={16} />;
  }
  return <IconDevice size={16} />;
}

interface CameraActionState {
  pending: boolean;
  error: string | null;
  message: string | null;
}

function CameraCard({
  camera,
  onActionDone,
}: {
  camera: CameraListResponse['cameras'][number];
  onActionDone: () => void;
}) {
  const [state, setState] = useState<CameraActionState>({ pending: false, error: null, message: null });
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  async function runAction(action: 'start' | 'stop') {
    setState({ pending: true, error: null, message: null });
    try {
      const res = await post<CameraActionResponse>(
        `/api/v1/cameras/${encodeURIComponent(camera.id)}/${action}`,
      );
      setState({ pending: false, error: null, message: res.message });
      onActionDone();
    } catch (err) {
      setState({ pending: false, error: errorMessage(err), message: null });
    }
  }

  async function deleteCamera() {
    setState({ pending: true, error: null, message: null });
    try {
      await del<unknown>(`/api/v1/cameras/${encodeURIComponent(camera.id)}`);
      setState({ pending: false, error: null, message: 'Camera deleted.' });
      onActionDone();
    } catch (err) {
      setState({ pending: false, error: errorMessage(err), message: null });
    } finally {
      setConfirmingDelete(false);
    }
  }

  return (
    <Card className="flex flex-col">
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-accent/10 text-accent">
            <SourceTypeIcon sourceType={camera.source_type} />
          </span>
          <div>
            <p className="font-medium text-ink">{camera.name || camera.id}</p>
            <p className="text-xs text-ink-faint">
              {camera.id} · {camera.source_type}
            </p>
          </div>
        </div>
        <Badge tone={camera.running ? 'ok' : 'neutral'} dot pulse={camera.running} caps>
          {camera.running ? 'running' : 'stopped'}
        </Badge>
      </div>

      <p className="mt-3 break-all rounded-lg border border-edge bg-canvas/50 px-3 py-2 font-mono text-xs text-ink-dim" title={camera.source}>
        {camera.source}
      </p>

      <dl className="mt-3 grid grid-cols-3 gap-2 text-xs">
        <div>
          <dt className="text-ink-faint">Target FPS</dt>
          <dd className="tnum text-ink">{formatNumber(camera.target_fps)}</dd>
        </div>
        <div>
          <dt className="text-ink-faint">Stream state</dt>
          <dd className="text-ink">{camera.status || '—'}</dd>
        </div>
        <div>
          <dt className="text-ink-faint">Created</dt>
          <dd className="tnum text-ink">{formatDateTime(camera.created_at)}</dd>
        </div>
      </dl>

      {!camera.enabled && (
        <p className="mt-2 text-xs text-warn">Camera is disabled — start is blocked until it is enabled.</p>
      )}

      {state.error && <p className="mt-3 rounded-lg bg-red-500/10 px-3 py-2 text-xs text-red-300">{state.error}</p>}
      {state.message && !state.error && (
        <p className="mt-3 rounded-lg bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">{state.message}</p>
      )}

      <div className="mt-auto flex flex-wrap items-center gap-2 pt-4">
        <button
          type="button"
          className="btn btn-ok"
          onClick={() => runAction('start')}
          disabled={state.pending || camera.running}
        >
          {state.pending ? <Spinner size={14} /> : <IconPlay size={14} />}
          Start
        </button>
        <button
          type="button"
          className="btn"
          onClick={() => runAction('stop')}
          disabled={state.pending || !camera.running}
        >
          {state.pending ? <Spinner size={14} /> : <IconStop size={14} />}
          Stop
        </button>
        {confirmingDelete ? (
          <span className="flex items-center gap-2">
            <button type="button" className="btn btn-danger" onClick={deleteCamera} disabled={state.pending}>
              Confirm delete
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => setConfirmingDelete(false)}
              aria-label="Cancel delete"
            >
              <IconX size={14} />
            </button>
          </span>
        ) : (
          <button
            type="button"
            className="btn btn-danger ml-auto"
            onClick={() => setConfirmingDelete(true)}
            disabled={state.pending}
          >
            <IconTrash size={14} />
            Delete
          </button>
        )}
      </div>
    </Card>
  );
}

const EMPTY_FORM = { id: '', name: '', source: '', targetFps: '', enabled: true };

function AddCameraForm({ onCreated }: { onCreated: () => void }) {
  const [form, setForm] = useState(EMPTY_FORM);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  function update<K extends keyof typeof EMPTY_FORM>(field: K, value: (typeof EMPTY_FORM)[K]) {
    setForm((prev) => ({ ...prev, [field]: value }));
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setSuccess(null);
    const source = form.source.trim();
    if (!source) {
      setError('Source is required — an rtsp:// URL, a device index like "0", or a file path.');
      return;
    }
    const payload: CameraCreatePayload = { source, enabled: form.enabled };
    if (form.id.trim()) payload.id = form.id.trim();
    if (form.name.trim()) payload.name = form.name.trim();
    const fps = Number(form.targetFps);
    if (form.targetFps.trim() && Number.isFinite(fps) && fps > 0) payload.target_fps = fps;

    setSubmitting(true);
    try {
      await post<unknown>('/api/v1/cameras', payload);
      setForm(EMPTY_FORM);
      setSuccess('Camera created.');
      onCreated();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Card className="mb-4">
      <CardTitle
        right={
          <span className="text-[11px] text-ink-faint">
            source: rtsp:// URL, device index ("0"), or file path
          </span>
        }
      >
        Add camera
      </CardTitle>
      <form onSubmit={handleSubmit} className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <div>
          <label htmlFor="cam-id" className="label">
            ID (optional)
          </label>
          <input id="cam-id" className="input" placeholder="front_door" value={form.id} onChange={(e) => update('id', e.target.value)} />
        </div>
        <div>
          <label htmlFor="cam-name" className="label">
            Name (optional)
          </label>
          <input id="cam-name" className="input" placeholder="Front door" value={form.name} onChange={(e) => update('name', e.target.value)} />
        </div>
        <div className="sm:col-span-2">
          <label htmlFor="cam-source" className="label">
            Source
          </label>
          <input id="cam-source" className="input" placeholder="rtsp://…" value={form.source} onChange={(e) => update('source', e.target.value)} />
        </div>
        <div>
          <label htmlFor="cam-fps" className="label">
            Target FPS
          </label>
          <input id="cam-fps" className="input" type="number" min="1" step="1" placeholder="15" value={form.targetFps} onChange={(e) => update('targetFps', e.target.value)} />
        </div>
        <div className="flex items-end gap-3 sm:col-span-2 xl:col-span-5">
          <label className="flex cursor-pointer items-center gap-2 text-sm text-ink-dim">
            <input
              type="checkbox"
              className="h-4 w-4 accent-[#22D3EE]"
              checked={form.enabled}
              onChange={(e) => update('enabled', e.target.checked)}
            />
            Enabled
          </label>
          <button type="submit" className="btn btn-primary ml-auto" disabled={submitting}>
            {submitting ? <Spinner size={14} /> : <IconPlus size={14} />}
            Add camera
          </button>
        </div>
      </form>
      {error && <p className="mt-3 rounded-lg bg-red-500/10 px-3 py-2 text-xs text-red-300">{error}</p>}
      {success && <p className="mt-3 rounded-lg bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">{success}</p>}
    </Card>
  );
}

function VideoRow({ video, onChanged }: { video: VideoItem; onChanged: () => void }) {
  const [pending, setPending] = useState<null | 'process' | 'delete'>(null);
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function process() {
    setPending('process');
    setError(null);
    try {
      await post<unknown>(`/api/v1/videos/${encodeURIComponent(video.id)}/process`);
      onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setPending(null);
    }
  }

  async function remove() {
    setPending('delete');
    setError(null);
    try {
      await del<unknown>(`/api/v1/videos/${encodeURIComponent(video.id)}`);
      onChanged();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setPending(null);
      setConfirming(false);
    }
  }

  return (
    <>
      <tr>
        <td className="max-w-[220px] truncate" title={video.original_name}>
          {video.original_name}
        </td>
        <td className="tnum">{formatBytes(video.size_bytes)}</td>
        <td className="tnum text-xs">
          {video.width && video.height ? `${video.width} × ${video.height}` : '—'}
        </td>
        <td className="tnum text-xs">{formatNumber(video.fps)}</td>
        <td className="tnum text-xs">{formatSeconds(video.duration_seconds)}</td>
        <td>
          <Badge tone={VIDEO_STATUS_TONES[video.status] ?? 'neutral'} caps>
            {video.status}
          </Badge>
        </td>
        <td className="max-w-[180px] truncate text-xs text-red-300" title={video.error ?? undefined}>
          {video.error ?? '—'}
        </td>
        <td>
          <div className="flex items-center justify-end gap-2">
            {confirming ? (
              <>
                <button type="button" className="btn btn-danger" onClick={remove} disabled={pending !== null}>
                  Confirm
                </button>
                <button type="button" className="btn" onClick={() => setConfirming(false)} aria-label="Cancel delete">
                  <IconX size={14} />
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={process}
                  disabled={pending !== null || video.status === 'processing'}
                >
                  {pending === 'process' ? <Spinner size={14} /> : <IconPlay size={14} />}
                  Process
                </button>
                <button
                  type="button"
                  className="btn btn-danger"
                  onClick={() => setConfirming(true)}
                  disabled={pending !== null}
                  aria-label={`Delete ${video.original_name}`}
                >
                  <IconTrash size={14} />
                </button>
              </>
            )}
          </div>
        </td>
      </tr>
      {error && (
        <tr>
          <td colSpan={8} className="bg-red-500/10 text-xs text-red-300">
            {error}
          </td>
        </tr>
      )}
    </>
  );
}

export function Cameras() {
  const cameras = usePolling<CameraListResponse>(fetchCameras, 5_000);
  const videos = usePolling<VideoListResponse>(fetchVideos, 10_000);
  const [showAddForm, setShowAddForm] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const cameraList = cameras.data?.cameras ?? [];
  const videoList = videos.data?.videos ?? [];

  async function handleFileSelected(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setUploading(true);
    setUploadError(null);
    setUploadSuccess(null);
    const form = new FormData();
    form.append('file', file);
    try {
      await upload<unknown>('/api/v1/videos/upload', form);
      setUploadSuccess(`Uploaded "${file.name}".`);
      videos.refresh();
    } catch (err) {
      setUploadError(errorMessage(err));
    } finally {
      setUploading(false);
    }
  }

  return (
    <div>
      <PageHeader
        title="Camera Management"
        description="Configure cameras, control their streams and manage uploaded videos."
        actions={
          <button type="button" className="btn btn-primary" onClick={() => setShowAddForm((v) => !v)}>
            {showAddForm ? <IconX size={14} /> : <IconPlus size={14} />}
            {showAddForm ? 'Close form' : 'Add camera'}
          </button>
        }
      />

      {showAddForm && <AddCameraForm onCreated={cameras.refresh} />}

      {cameras.error && !cameras.data ? (
        <ErrorState error={cameras.error} onRetry={cameras.refresh} />
      ) : cameras.loading && !cameras.data ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {Array.from({ length: 3 }, (_, i) => (
            <Skeleton key={i} className="h-56 w-full" />
          ))}
        </div>
      ) : cameraList.length === 0 ? (
        <EmptyState
          title="No cameras yet"
          description={'Add your first camera with the form above — an rtsp:// URL, a device index like "0", or a file path.'}
          icon={<IconCamera size={20} />}
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {cameraList.map((camera) => (
            <CameraCard key={camera.id} camera={camera} onActionDone={cameras.refresh} />
          ))}
        </div>
      )}

      <div className="mt-6">
        <Card pad={false}>
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-edge px-5 py-4">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-ink-dim">
              Uploaded videos
            </h2>
            <div className="flex items-center gap-3">
              {uploading && (
                <span className="flex items-center gap-2 text-xs text-ink-dim">
                  <Spinner size={14} />
                  Uploading…
                </span>
              )}
              <input
                ref={fileInputRef}
                type="file"
                className="hidden"
                accept="video/*"
                onChange={handleFileSelected}
              />
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => fileInputRef.current?.click()}
                disabled={uploading}
              >
                <IconUpload size={14} />
                Upload video
              </button>
            </div>
          </div>

          {(uploadError || uploadSuccess) && (
            <div className={`px-5 py-2 text-xs ${uploadError ? 'bg-red-500/10 text-red-300' : 'bg-emerald-500/10 text-emerald-300'}`}>
              {uploadError ?? uploadSuccess}
            </div>
          )}

          {videos.error && !videos.data ? (
            <div className="p-5">
              <ErrorState error={videos.error} onRetry={videos.refresh} compact />
            </div>
          ) : videos.loading && !videos.data ? (
            <div className="space-y-2 p-5">
              {Array.from({ length: 3 }, (_, i) => (
                <Skeleton key={i} className="h-10 w-full" />
              ))}
            </div>
          ) : videoList.length === 0 ? (
            <div className="p-5">
              <EmptyState
                compact
                title="No videos uploaded yet"
                description="Upload a video file to analyze it with the detection pipeline."
                icon={<IconFilm size={20} />}
              />
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="data-table min-w-[900px]">
                <thead>
                  <tr>
                    <th>Video</th>
                    <th>Size</th>
                    <th>Resolution</th>
                    <th>FPS</th>
                    <th>Duration</th>
                    <th>Status</th>
                    <th>Error</th>
                    <th className="text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {videoList.map((video) => (
                    <VideoRow key={video.id} video={video} onChanged={videos.refresh} />
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
