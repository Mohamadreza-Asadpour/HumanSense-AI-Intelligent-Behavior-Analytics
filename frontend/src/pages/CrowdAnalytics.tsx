import { useMemo } from 'react';
import { get } from '../api/client';
import type { CrowdResponse } from '../api/types';
import { Badge, toneForLevel } from '../components/Badge';
import { Card, CardTitle } from '../components/Card';
import { EmptyState } from '../components/EmptyState';
import { ErrorState } from '../components/ErrorState';
import { IconCrowd } from '../components/icons';
import { PageHeader } from '../components/PageHeader';
import { Skeleton } from '../components/Spinner';
import { StatCard } from '../components/StatCard';
import { usePolling } from '../hooks/usePolling';
import {
  CHART_SERIES_COLORS,
  chartAxisStyle,
  chartGridStyle,
  chartTooltipStyle,
  formatTimeOfDay,
} from '../lib/format';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const fetchCrowd = () => get<CrowdResponse>('/api/v1/analytics/crowd');

type ChartRow = Record<string, string | number>;

export function CrowdAnalytics() {
  const crowd = usePolling<CrowdResponse>(fetchCrowd, 5_000);
  const data = crowd.data;

  const { chartRows, cameraIds } = useMemo(() => {
    const rows = new Map<number, ChartRow>();
    const cameras: string[] = [];
    if (data) {
      for (const point of data.history) {
        if (!cameras.includes(point.camera_id)) cameras.push(point.camera_id);
        const ts = new Date(point.timestamp).getTime();
        if (Number.isNaN(ts)) continue;
        const existing = rows.get(ts);
        if (existing) {
          existing[point.camera_id] = point.total_count;
        } else {
          rows.set(ts, {
            time: formatTimeOfDay(point.timestamp),
            [point.camera_id]: point.total_count,
          });
        }
      }
    }
    const sorted = [...rows.entries()].sort((a, b) => a[0] - b[0]).map(([, row]) => row);
    return { chartRows: sorted, cameraIds: cameras };
  }, [data]);

  const current = data?.current ?? null;

  return (
    <div>
      <PageHeader
        title="Crowd Analytics"
        description="Occupancy over time and per-zone density levels."
      />

      {crowd.error && !data ? (
        <ErrorState error={crowd.error} onRetry={crowd.refresh} />
      ) : crowd.loading && !data ? (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {Array.from({ length: 4 }, (_, i) => (
              <StatCard key={i} label="" value="" loading />
            ))}
          </div>
          <Skeleton className="h-72 w-full" />
        </div>
      ) : data ? (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              label="Current occupancy"
              value={current ? current.total_count : '—'}
              sub={current ? `camera ${current.camera_id}` : 'no active camera'}
              icon={<IconCrowd size={16} />}
              tone="accent"
            />
            <StatCard
              label="Overall level"
              value={current ? current.overall_level : '—'}
              icon={<IconCrowd size={16} />}
              tone="violet"
            />
            <StatCard
              label="Zones reported"
              value={current ? current.zones.length : 0}
              icon={<IconCrowd size={16} />}
            />
            <StatCard
              label="Thresholds"
              value={
                data.thresholds
                  ? `${data.thresholds.low} / ${data.thresholds.medium} / ${data.thresholds.high}`
                  : '—'
              }
              sub="low / medium / high"
              icon={<IconCrowd size={16} />}
            />
          </div>

          <Card>
            <CardTitle>Occupancy over time</CardTitle>
            {chartRows.length === 0 || cameraIds.length === 0 ? (
              <EmptyState
                title="No crowd history yet"
                description="The occupancy chart fills in while cameras report crowd counts. Start a camera to begin collecting history."
                icon={<IconCrowd size={20} />}
              />
            ) : (
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartRows} margin={{ top: 8, right: 12, bottom: 8, left: -12 }}>
                    <CartesianGrid {...chartGridStyle} vertical={false} />
                    <XAxis dataKey="time" {...chartAxisStyle} minTickGap={40} />
                    <YAxis allowDecimals={false} {...chartAxisStyle} />
                    <Tooltip {...chartTooltipStyle} />
                    {cameraIds.length > 1 && (
                      <Legend wrapperStyle={{ color: '#8B98A9', fontSize: 12 }} />
                    )}
                    {cameraIds.map((cameraId, index) => (
                      <Line
                        key={cameraId}
                        type="monotone"
                        dataKey={cameraId}
                        name={cameraId}
                        stroke={CHART_SERIES_COLORS[index % CHART_SERIES_COLORS.length]}
                        strokeWidth={2}
                        dot={false}
                        activeDot={{ r: 3 }}
                        connectNulls
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
            <p className="mt-3 text-xs text-ink-faint">
              Counts are bounding-box based approximations of occupancy, not true density estimates.
              {data.note ? ` ${data.note}` : ''}
            </p>
          </Card>

          <Card>
            <CardTitle>Current zones</CardTitle>
            {!current || current.zones.length === 0 ? (
              <EmptyState
                compact
                title="No crowd zones reported"
                description="Zones appear here once a running camera reports per-zone crowd data."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="data-table min-w-[560px]">
                  <thead>
                    <tr>
                      <th>Zone</th>
                      <th>Name</th>
                      <th>Persons</th>
                      <th>Capacity</th>
                      <th>Density</th>
                    </tr>
                  </thead>
                  <tbody>
                    {current.zones.map((zone) => (
                      <tr key={zone.zone_id}>
                        <td className="font-mono text-xs">{zone.zone_id}</td>
                        <td>{zone.name}</td>
                        <td className="tnum">{zone.person_count}</td>
                        <td className="tnum">{zone.capacity ?? '—'}</td>
                        <td>
                          <Badge tone={toneForLevel(zone.density_level)} caps>
                            {zone.density_level}
                          </Badge>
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
