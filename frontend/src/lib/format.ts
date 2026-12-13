/** Formatting and small rendering helpers shared across pages. */

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let unit = 'B';
  for (const next of units) {
    if (value < 1024) break;
    value /= 1024;
    unit = next;
  }
  return `${value.toFixed(value >= 100 ? 0 : 1)} ${unit}`;
}

export function formatSeconds(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  const totalSeconds = Math.round(seconds);
  const h = Math.floor(totalSeconds / 3600);
  const m = Math.floor((totalSeconds % 3600) / 60);
  const s = totalSeconds % 60;
  if (h > 0) return `${h}h ${m}m ${s}s`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

export function formatUptime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor((seconds % 86400) / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (days > 0) return `${days}d ${hours}h ${minutes}m`;
  if (hours > 0) return `${hours}h ${minutes}m`;
  return formatSeconds(seconds);
}

/** Time-of-day rendering for event / frame timestamps. */
export function formatTimeOfDay(timestamp: string | null | undefined): string {
  if (!timestamp) return '—';
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return timestamp;
  return date.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function formatDateTime(timestamp: string | null | undefined): string {
  if (!timestamp) return '—';
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return timestamp;
  return date.toLocaleString([], {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

/** Confidence values are 0..1; render as a percentage. */
export function formatConfidence(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  const pct = value <= 1 ? value * 100 : value;
  return `${Math.round(pct)}%`;
}

export function formatNumber(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return value.toLocaleString();
}

/** Renders whatever image_size carries: `[w, h]` or `{width, height}`. */
export function formatImageSize(
  size: number[] | { width: number; height: number } | undefined,
): string {
  if (!size) return '—';
  if (Array.isArray(size) && size.length >= 2) {
    return `${size[0]} × ${size[1]}`;
  }
  if (!Array.isArray(size) && typeof size === 'object') {
    return `${size.width} × ${size.height}`;
  }
  return String(size);
}

export function formatMs(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return `${Math.round(value)} ms`;
}

// ---------------------------------------------------------------------------
// Recharts shared theming
// ---------------------------------------------------------------------------

export const CHART_SERIES_COLORS = ['#22D3EE', '#A78BFA', '#34D399', '#FBBF24', '#F87171', '#60A5FA', '#F472B6'];

export const chartTooltipStyle = {
  contentStyle: {
    backgroundColor: '#111823',
    border: '1px solid #1E2A3A',
    borderRadius: 8,
    fontSize: 12,
    color: '#E6EDF3',
  },
  labelStyle: { color: '#8B98A9', fontSize: 11 },
  itemStyle: { color: '#E6EDF3', fontSize: 12 },
} as const;

export const chartAxisStyle = {
  tick: { fill: '#8B98A9', fontSize: 11 },
  axisLine: { stroke: '#1E2A3A' },
  tickLine: false as const,
} as const;

export const chartGridStyle = {
  stroke: '#1E2A3A',
  strokeDasharray: '3 3',
} as const;
