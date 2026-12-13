import { Link } from 'react-router-dom';
import { get } from '../api/client';
import type { AnalyticsOverview, SystemStatus } from '../api/types';
import { Badge } from '../components/Badge';
import { Card, CardTitle } from '../components/Card';
import { EmptyState } from '../components/EmptyState';
import { ErrorState } from '../components/ErrorState';
import {
  IconActivity,
  IconAlert,
  IconCamera,
  IconCrowd,
  IconLive,
} from '../components/icons';
import { PageHeader } from '../components/PageHeader';
import { SeverityBadge } from '../components/Badge';
import { Skeleton } from '../components/Spinner';
import { StatCard } from '../components/StatCard';
import { useEventStream } from '../hooks/useEventStream';
import { usePolling } from '../hooks/usePolling';
import { formatNumber, formatTimeOfDay, formatUptime } from '../lib/format';

const fetchOverview = () => get<AnalyticsOverview>('/api/v1/analytics/overview');
const fetchSystemStatus = () => get<SystemStatus>('/api/v1/system/status');

export function Dashboard() {
  const overview = usePolling<AnalyticsOverview>(fetchOverview, 5_000);
  const sysStatus = usePolling<SystemStatus>(fetchSystemStatus, 5_000);
  const stream = useEventStream(50);

  const overviewData = overview.data;
  const showOverviewSkeleton = overview.loading && !overviewData && !overview.error;

  const recentEvents = stream.events.slice(0, 8);

  return (
    <div>
      <PageHeader
        title="Dashboard"
        description="Real-time overview of cameras, detections and system health."
        actions={<Badge tone={overviewData && !overviewData.system_healthy ? 'danger' : 'ok'} dot pulse>
          {overviewData ? (overviewData.system_healthy ? 'System healthy' : 'System degraded') : '—'}
        </Badge>}
      />

      {overview.error && !overviewData ? (
        <ErrorState error={overview.error} onRetry={overview.refresh} />
      ) : showOverviewSkeleton ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {Array.from({ length: 6 }, (_, i) => (
            <StatCard key={i} label="" value="" loading />
          ))}
        </div>
      ) : overviewData ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
          <StatCard
            label="Active cameras"
            value={`${formatNumber(overviewData.cameras_running)} / ${formatNumber(overviewData.cameras_total)}`}
            sub="running / configured"
            icon={<IconCamera size={16} />}
          />
          <StatCard
            label="People count"
            value={formatNumber(overviewData.people_count)}
            sub="currently detected"
            icon={<IconCrowd size={16} />}
            tone="accent"
          />
          <StatCard
            label="Crowd level"
            value={overviewData.crowd_level}
            icon={<IconCrowd size={16} />}
            tone="violet"
          />
          <StatCard
            label="Falls (24h)"
            value={formatNumber(overviewData.fall_events_24h)}
            sub="suspected + confirmed"
            icon={<IconAlert size={16} />}
            tone={overviewData.fall_events_24h > 0 ? 'danger' : 'default'}
          />
          <StatCard
            label="Active events (1h)"
            value={formatNumber(overviewData.active_events_1h)}
            icon={<IconActivity size={16} />}
            tone={overviewData.active_events_1h > 0 ? 'warn' : 'default'}
          />
          <StatCard
            label="Processing FPS"
            value={formatNumber(Math.round(overviewData.processing_fps * 10) / 10)}
            sub={`classifier: ${overviewData.classifier_source}`}
            icon={<IconLive size={16} />}
          />
        </div>
      ) : null}

      {overviewData && overviewData.cameras_total === 0 && (
        <div className="mt-4">
          <EmptyState
            title="No cameras yet — add one in Camera Management"
            description="Once a camera is configured and running, detections and analytics will show up here."
            icon={<IconCamera size={20} />}
            action={
              <Link to="/cameras" className="btn btn-primary">
                Open Camera Management
              </Link>
            }
          />
        </div>
      )}

      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardTitle
            right={
              <Badge tone={stream.connected ? 'ok' : 'warn'} dot pulse={stream.connected}>
                {stream.connected ? 'Live stream connected' : stream.attempts > 0 ? `Reconnecting (attempt ${stream.attempts})` : 'Connecting…'}
              </Badge>
            }
          >
            Live events
          </CardTitle>
          {recentEvents.length === 0 ? (
            <p className="py-6 text-center text-sm text-ink-faint">
              No events received yet — waiting for the event stream…
            </p>
          ) : (
            <ul className="divide-y divide-edge/60">
              {recentEvents.map((event) => (
                <li key={event.event_id} className="animate-slide-in flex items-center gap-3 py-2.5 text-sm">
                  <span className="tnum w-20 shrink-0 text-xs text-ink-faint">
                    {formatTimeOfDay(event.timestamp)}
                  </span>
                  <SeverityBadge severity={event.severity} />
                  <span className="truncate font-mono text-xs text-ink" title={event.event_type}>
                    {event.event_type}
                  </span>
                  <span className="ml-auto hidden truncate text-xs text-ink-dim sm:block">
                    {event.camera_id}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card>
          <CardTitle>System health</CardTitle>
          {sysStatus.error && !sysStatus.data ? (
            <ErrorState error={sysStatus.error} onRetry={sysStatus.refresh} compact />
          ) : sysStatus.loading && !sysStatus.data ? (
            <div className="space-y-3">
              {Array.from({ length: 5 }, (_, i) => (
                <Skeleton key={i} className="h-4 w-full" />
              ))}
            </div>
          ) : sysStatus.data ? (
            <dl className="space-y-3 text-sm">
              <div className="flex items-center justify-between">
                <dt className="text-ink-dim">Status</dt>
                <dd>
                  <Badge tone={sysStatus.data.status === 'ok' ? 'ok' : 'warn'} caps>
                    {sysStatus.data.status}
                  </Badge>
                </dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-ink-dim">Version</dt>
                <dd className="tnum text-ink">{sysStatus.data.version}</dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-ink-dim">Environment</dt>
                <dd className="text-ink">{sysStatus.data.environment}</dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-ink-dim">Database</dt>
                <dd className="text-ink">{sysStatus.data.database}</dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-ink-dim">Cameras</dt>
                <dd className="tnum text-ink">
                  {sysStatus.data.cameras_running} running / {sysStatus.data.cameras_total} total
                </dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-ink-dim">Uptime</dt>
                <dd className="tnum text-ink">{formatUptime(sysStatus.data.uptime_seconds)}</dd>
              </div>
            </dl>
          ) : null}
        </Card>
      </div>
    </div>
  );
}
