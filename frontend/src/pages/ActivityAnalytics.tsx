import { useMemo } from 'react';
import { get } from '../api/client';
import type { ActivitiesResponse, MovementResponse } from '../api/types';
import { Badge } from '../components/Badge';
import { Card, CardTitle } from '../components/Card';
import { EmptyState } from '../components/EmptyState';
import { ErrorState } from '../components/ErrorState';
import { IconActivity } from '../components/icons';
import { PageHeader } from '../components/PageHeader';
import { Skeleton } from '../components/Spinner';
import { usePolling } from '../hooks/usePolling';
import {
  CHART_SERIES_COLORS,
  chartAxisStyle,
  chartGridStyle,
  chartTooltipStyle,
  formatConfidence,
  formatTimeOfDay,
} from '../lib/format';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const fetchActivities = () => get<ActivitiesResponse>('/api/v1/analytics/activities');
const fetchMovement = () => get<MovementResponse>('/api/v1/analytics/movement');

function classifierNote(source: string): string {
  const normalized = source.trim().toLowerCase();
  if (normalized === 'lstm') {
    return 'Activity labels come from the trained LSTM sequence classifier.';
  }
  if (normalized.includes('rule')) {
    return 'Activity labels come from rule-based heuristics over pose and movement signals — no learned sequence model is active.';
  }
  return `Activity classifier source reported by the backend: "${source}".`;
}

/** Only primitive values are rendered as movement chips. */
function movementEntries(movement: Record<string, unknown>): Array<[string, string]> {
  return Object.entries(movement)
    .filter(([, value]) => typeof value === 'number' || typeof value === 'string' || typeof value === 'boolean')
    .map(([key, value]) => [key, String(value)]);
}

export function ActivityAnalytics() {
  const activities = usePolling<ActivitiesResponse>(fetchActivities, 5_000);
  const movement = usePolling<MovementResponse>(fetchMovement, 10_000);

  const data = activities.data;
  const chartRows = useMemo(() => {
    if (!data) return [];
    return Object.entries(data.distribution)
      .map(([activity, count]) => ({ activity, count }))
      .sort((a, b) => b.count - a.count);
  }, [data]);

  const classifierSource = data?.classifier ?? '';

  return (
    <div>
      <PageHeader
        title="Activity Analytics"
        description="What the models currently see people doing across all cameras."
        actions={
          classifierSource ? (
            <Badge tone={classifierSource.toLowerCase() === 'lstm' ? 'violet' : 'neutral'} className="font-mono">
              classifier: {classifierSource}
            </Badge>
          ) : undefined
        }
      />

      {activities.error && !data ? (
        <ErrorState error={activities.error} onRetry={activities.refresh} />
      ) : activities.loading && !data ? (
        <div className="space-y-4">
          <Skeleton className="h-72 w-full" />
          <Skeleton className="h-64 w-full" />
        </div>
      ) : data ? (
        <div className="space-y-4">
          <Card>
            <CardTitle>Activity distribution</CardTitle>
            {chartRows.length === 0 ? (
              <EmptyState
                title="No activity recorded yet"
                description="The distribution chart appears once the pipeline has classified at least one person."
                icon={<IconActivity size={20} />}
              />
            ) : (
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartRows} margin={{ top: 8, right: 12, bottom: 8, left: -12 }}>
                    <CartesianGrid {...chartGridStyle} vertical={false} />
                    <XAxis dataKey="activity" {...chartAxisStyle} interval={0} angle={-20} textAnchor="end" height={60} />
                    <YAxis allowDecimals={false} {...chartAxisStyle} />
                    <Tooltip cursor={{ fill: 'rgba(255,255,255,0.04)' }} {...chartTooltipStyle} />
                    <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                      {chartRows.map((row, index) => (
                        <Cell key={row.activity} fill={CHART_SERIES_COLORS[index % CHART_SERIES_COLORS.length]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
            <p className="mt-3 text-xs text-ink-faint">{classifierNote(classifierSource)}</p>
          </Card>

          <Card>
            <CardTitle>Recent activity records</CardTitle>
            {data.recent.length === 0 ? (
              <EmptyState
                compact
                title="No recent activity records"
                description="Per-track activity records will be listed here as the classifier reports them."
              />
            ) : (
              <ul className="divide-y divide-edge/60">
                {data.recent.slice(0, 12).map((record, index) => (
                  <li key={`${record.camera_id}-${record.track_id ?? 'na'}-${record.started_at}-${index}`} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2.5 text-sm">
                    <span className="font-mono text-xs text-accent">{record.activity}</span>
                    <span className="text-xs text-ink-dim">camera {record.camera_id}</span>
                    <span className="tnum text-xs text-ink-dim">track #{String(record.track_id ?? '—')}</span>
                    <span className="tnum text-xs text-ink-dim">{formatConfidence(record.confidence)}</span>
                    <span className="tnum ml-auto text-xs text-ink-faint">
                      {formatTimeOfDay(record.started_at)} → {record.ended_at ? formatTimeOfDay(record.ended_at) : 'ongoing'}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Card>

          <Card>
            <CardTitle>Movement detail per track</CardTitle>
            {movement.error && !movement.data ? (
              <ErrorState error={movement.error} onRetry={movement.refresh} compact />
            ) : movement.loading && !movement.data ? (
              <Skeleton className="h-32 w-full" />
            ) : movement.data && movement.data.cameras.length > 0 ? (
              <div className="space-y-4">
                {movement.data.cameras.map((camera) => (
                  <div key={camera.camera_id}>
                    <p className="mb-2 text-xs font-medium uppercase tracking-wide text-ink-dim">
                      Camera {camera.camera_id}
                    </p>
                    {camera.tracks.length === 0 ? (
                      <p className="text-sm text-ink-faint">No active tracks.</p>
                    ) : (
                      <ul className="space-y-2">
                        {camera.tracks.map((track) => (
                          <li key={String(track.track_id)} className="flex flex-wrap items-center gap-2 rounded-lg border border-edge bg-canvas/50 px-3 py-2">
                            <span className="tnum font-mono text-xs text-ink">#{String(track.track_id)}</span>
                            <span className="font-mono text-xs text-accent">{track.activity}</span>
                            {movementEntries(track.movement).map(([key, value]) => (
                              <span key={key} className="tnum rounded-full border border-edge bg-panel px-2 py-0.5 text-[11px] text-ink-dim">
                                {key}: {value}
                              </span>
                            ))}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                ))}
                {movement.data.note && <p className="text-xs text-ink-faint">{movement.data.note}</p>}
              </div>
            ) : (
              <EmptyState compact title="No movement data available" description="Movement detail appears while tracks are active on running cameras." />
            )}
          </Card>
        </div>
      ) : null}
    </div>
  );
}
