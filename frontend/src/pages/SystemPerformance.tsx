import { useEffect, useState } from 'react';
import { errorMessage, get, post } from '../api/client';
import type {
  DetectionConfigResponse,
  DetectionStatus,
  SystemMetrics,
} from '../api/types';
import { Badge } from '../components/Badge';
import { Card, CardTitle } from '../components/Card';
import { EmptyState } from '../components/EmptyState';
import { ErrorState } from '../components/ErrorState';
import { IconSystem } from '../components/icons';
import { PageHeader } from '../components/PageHeader';
import { Skeleton, Spinner } from '../components/Spinner';
import { StatCard } from '../components/StatCard';
import { usePolling } from '../hooks/usePolling';
import { formatImageSize, formatMs, formatNumber } from '../lib/format';

const fetchMetrics = () => get<SystemMetrics>('/api/v1/system/metrics');
const fetchDetectionStatus = () => get<DetectionStatus>('/api/v1/detection/status');

interface LatencyBar {
  label: string;
  value: number;
  color: string;
}

function healthChips(health: Record<string, unknown>): Array<[string, string]> {
  return Object.entries(health)
    .filter(
      ([, value]) =>
        typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean',
    )
    .slice(0, 4)
    .map(([key, value]) => [key, String(value)]);
}

export function SystemPerformance() {
  const metrics = usePolling<SystemMetrics>(fetchMetrics, 2_000);
  const detection = usePolling<DetectionStatus>(fetchDetectionStatus, 15_000);
  const data = metrics.data;
  const detectionData = detection.data;

  // --- Detection config editor state -------------------------------------
  const [confidence, setConfidence] = useState<number | null>(null);
  const [iou, setIou] = useState<number | null>(null);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);

  useEffect(() => {
    if (!dirty && detectionData) {
      setConfidence(detectionData.confidence);
      setIou(detectionData.iou_threshold);
    }
  }, [detectionData, dirty]);

  async function saveConfig() {
    if (confidence === null || iou === null) return;
    setSaving(true);
    setSaveError(null);
    setSaveMessage(null);
    try {
      const res = await post<DetectionConfigResponse>('/api/v1/detection/config', {
        confidence,
        iou_threshold: iou,
      });
      setSaveMessage(`Saved — applies to: ${res.applies_to} (confidence ${res.confidence}, IoU ${res.iou_threshold})`);
      setDirty(false);
      detection.refresh();
    } catch (err) {
      setSaveError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  const dropRate =
    data && data.frames_processed + data.frames_dropped > 0
      ? (data.frames_dropped / (data.frames_processed + data.frames_dropped)) * 100
      : null;

  const latencyBars: LatencyBar[] = [];
  let latencyMax = 0;
  if (data) {
    const entries: LatencyBar[] = [
      { label: 'Detection', value: data.latency_ms.detection, color: '#22D3EE' },
      { label: 'Pose', value: data.latency_ms.pose, color: '#A78BFA' },
      { label: 'Activity', value: data.latency_ms.activity, color: '#34D399' },
      { label: 'Total', value: data.latency_ms.total, color: '#E6EDF3' },
    ];
    for (const entry of entries) {
      if (Number.isFinite(entry.value)) {
        latencyBars.push(entry);
        latencyMax = Math.max(latencyMax, entry.value);
      }
    }
  }

  return (
    <div>
      <PageHeader
        title="System Performance"
        description="Throughput, latency, loaded models and per-camera stream health."
        actions={
          <Badge tone="accent" dot pulse>
            polling every 2s
          </Badge>
        }
      />

      {metrics.error && !data ? (
        <ErrorState error={metrics.error} onRetry={metrics.refresh} />
      ) : metrics.loading && !data ? (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {Array.from({ length: 4 }, (_, i) => (
              <StatCard key={i} label="" value="" loading />
            ))}
          </div>
          <Skeleton className="h-64 w-full" />
        </div>
      ) : data ? (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              label="Processing FPS"
              value={formatNumber(Math.round(data.processing_fps * 10) / 10)}
              icon={<IconSystem size={16} />}
              tone="accent"
            />
            <StatCard
              label="Frames processed"
              value={formatNumber(data.frames_processed)}
              icon={<IconSystem size={16} />}
            />
            <StatCard
              label="Frames dropped"
              value={formatNumber(data.frames_dropped)}
              icon={<IconSystem size={16} />}
              tone={data.frames_dropped > 0 ? 'warn' : 'default'}
            />
            <StatCard
              label="Drop rate"
              value={dropRate !== null ? `${dropRate.toFixed(1)}%` : '—'}
              icon={<IconSystem size={16} />}
              tone={dropRate !== null && dropRate > 5 ? 'danger' : 'ok'}
            />
          </div>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <Card>
              <CardTitle>Latency breakdown</CardTitle>
              {latencyBars.length === 0 ? (
                <EmptyState compact title="No latency data reported yet" />
              ) : (
                <ul className="space-y-3">
                  {latencyBars.map((bar) => (
                    <li key={bar.label}>
                      <div className="mb-1 flex items-center justify-between text-xs">
                        <span className={bar.label === 'Total' ? 'font-semibold text-ink' : 'text-ink-dim'}>
                          {bar.label}
                        </span>
                        <span className="tnum text-ink">{formatMs(bar.value)}</span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-canvas">
                        <div
                          className="h-full rounded-full transition-all duration-150"
                          style={{
                            width: latencyMax > 0 ? `${Math.max(2, (bar.value / latencyMax) * 100)}%` : '0%',
                            backgroundColor: bar.color,
                            opacity: bar.label === 'Total' ? 0.45 : 1,
                          }}
                        />
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </Card>

            <Card>
              <CardTitle>Detection configuration</CardTitle>
              {detection.error && !detectionData ? (
                <ErrorState error={detection.error} onRetry={detection.refresh} compact />
              ) : detection.loading && !detectionData ? (
                <Skeleton className="h-40 w-full" />
              ) : detectionData && confidence !== null && iou !== null ? (
                <div className="space-y-4">
                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <label htmlFor="conf-slider" className="text-ink-dim">
                        Confidence threshold
                      </label>
                      <span className="tnum text-ink">{confidence.toFixed(2)}</span>
                    </div>
                    <input
                      id="conf-slider"
                      type="range"
                      min={0.05}
                      max={0.95}
                      step={0.01}
                      value={confidence}
                      onChange={(e) => {
                        setConfidence(Number(e.target.value));
                        setDirty(true);
                        setSaveMessage(null);
                      }}
                      className="w-full"
                      style={{ accentColor: '#22D3EE' }}
                    />
                  </div>
                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <label htmlFor="iou-slider" className="text-ink-dim">
                        IoU threshold
                      </label>
                      <span className="tnum text-ink">{iou.toFixed(2)}</span>
                    </div>
                    <input
                      id="iou-slider"
                      type="range"
                      min={0.05}
                      max={0.95}
                      step={0.01}
                      value={iou}
                      onChange={(e) => {
                        setIou(Number(e.target.value));
                        setDirty(true);
                        setSaveMessage(null);
                      }}
                      className="w-full"
                      style={{ accentColor: '#22D3EE' }}
                    />
                  </div>
                  <div className="flex items-center gap-3">
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={saveConfig}
                      disabled={!dirty || saving}
                    >
                      {saving ? <Spinner size={14} /> : null}
                      Save config
                    </button>
                    {dirty && <span className="text-xs text-warn">Unsaved changes</span>}
                  </div>
                  {saveError && (
                    <p className="rounded-lg bg-red-500/10 px-3 py-2 text-xs text-red-300">{saveError}</p>
                  )}
                  {saveMessage && (
                    <p className="rounded-lg bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">{saveMessage}</p>
                  )}
                  <dl className="grid grid-cols-2 gap-2 border-t border-edge pt-3 text-xs">
                    <div>
                      <dt className="text-ink-faint">Model</dt>
                      <dd className="text-ink">{detectionData.model}</dd>
                    </div>
                    <div>
                      <dt className="text-ink-faint">Device</dt>
                      <dd className="text-ink">{detectionData.device}</dd>
                    </div>
                    <div>
                      <dt className="text-ink-faint">Image size</dt>
                      <dd className="tnum text-ink">{formatImageSize(detectionData.image_size)}</dd>
                    </div>
                    <div>
                      <dt className="text-ink-faint">Tracker</dt>
                      <dd className="text-ink">{detectionData.tracker}</dd>
                    </div>
                    <div>
                      <dt className="text-ink-faint">Pose backend</dt>
                      <dd className="text-ink">{detectionData.pose_backend}</dd>
                    </div>
                    <div>
                      <dt className="text-ink-faint">Activity classifier</dt>
                      <dd className="text-ink">
                        {detectionData.activity_classifier}
                        <span className="ml-1 text-ink-faint">({detectionData.activity_classifier_source})</span>
                      </dd>
                    </div>
                  </dl>
                </div>
              ) : (
                <EmptyState compact title="Detection status unavailable" />
              )}
            </Card>
          </div>

          <Card>
            <CardTitle>Loaded models</CardTitle>
            {data.models.loaded_models.length === 0 ? (
              <EmptyState compact title="No models loaded" description="The inference pipeline has not reported any loaded models yet." />
            ) : (
              <div className="overflow-x-auto">
                <table className="data-table min-w-[520px]">
                  <thead>
                    <tr>
                      <th>Reference</th>
                      <th>Task</th>
                      <th>Device</th>
                      <th>Load time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.models.loaded_models.map((model) => (
                      <tr key={`${model.reference}-${model.task}`}>
                        <td className="font-mono text-xs">{model.reference}</td>
                        <td className="text-xs">{model.task}</td>
                        <td className="text-xs">{model.device}</td>
                        <td className="tnum text-xs">{formatMs(model.load_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="mt-3 text-xs text-ink-faint">
              Requested device: {data.models.requested_device} · resolved: {data.models.resolved_device}
            </p>
          </Card>

          <Card>
            <CardTitle>Per-camera stream health</CardTitle>
            {data.cameras.length === 0 ? (
              <EmptyState compact title="No cameras registered" description="Camera stream health appears here once cameras are configured." />
            ) : (
              <div className="overflow-x-auto">
                <table className="data-table min-w-[980px]">
                  <thead>
                    <tr>
                      <th>Camera</th>
                      <th>State</th>
                      <th>FPS</th>
                      <th>Captured</th>
                      <th>Processed</th>
                      <th>Dropped</th>
                      <th>People</th>
                      <th>Latency</th>
                      <th>Stream health</th>
                      <th>Error</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.cameras.map((camera) => (
                      <tr key={camera.camera_id}>
                        <td className="font-mono text-xs">{camera.camera_id}</td>
                        <td>
                          <Badge tone={camera.running ? 'ok' : 'neutral'} dot pulse={camera.running} caps>
                            {camera.state || (camera.running ? 'running' : 'stopped')}
                          </Badge>
                        </td>
                        <td className="tnum text-xs">{formatNumber(Math.round(camera.fps * 10) / 10)}</td>
                        <td className="tnum text-xs">{formatNumber(camera.frames_captured)}</td>
                        <td className="tnum text-xs">{formatNumber(camera.frames_processed)}</td>
                        <td className="tnum text-xs">{formatNumber(camera.frames_dropped)}</td>
                        <td className="tnum text-xs">{formatNumber(camera.people_count)}</td>
                        <td className="tnum text-xs">{formatMs(camera.latency_ms)}</td>
                        <td>
                          <div className="flex flex-wrap gap-1">
                            {healthChips(camera.stream_health).map(([key, value]) => (
                              <span
                                key={key}
                                className="tnum rounded-full border border-edge bg-canvas px-2 py-0.5 text-[11px] text-ink-dim"
                                title={`${key}: ${value}`}
                              >
                                {key}: {value}
                              </span>
                            ))}
                          </div>
                        </td>
                        <td className="max-w-[200px] truncate text-xs text-red-300" title={camera.error ?? undefined}>
                          {camera.error ?? '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </div>
      ) : null}
    </div>
  );
}
