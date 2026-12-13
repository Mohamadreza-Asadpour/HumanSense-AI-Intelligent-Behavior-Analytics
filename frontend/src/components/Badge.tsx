import type { ReactNode } from 'react';

export type BadgeTone =
  | 'neutral'
  | 'info'
  | 'low'
  | 'medium'
  | 'high'
  | 'critical'
  | 'ok'
  | 'warn'
  | 'danger'
  | 'accent'
  | 'violet';

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: 'border-slate-600/40 bg-slate-500/10 text-slate-300',
  info: 'border-slate-600/40 bg-slate-500/10 text-slate-300',
  low: 'border-blue-500/40 bg-blue-500/10 text-blue-300',
  medium: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
  high: 'border-orange-500/40 bg-orange-500/10 text-orange-300',
  critical: 'border-red-500/40 bg-red-500/10 text-red-300',
  ok: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300',
  warn: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
  danger: 'border-red-500/40 bg-red-500/10 text-red-300',
  accent: 'border-accent/40 bg-accent/10 text-accent',
  violet: 'border-accent-violet/40 bg-accent-violet/10 text-accent-violet',
};

export interface BadgeProps {
  tone?: BadgeTone;
  children: ReactNode;
  /** Small status dot in front of the label. */
  dot?: boolean;
  /** Pulse the dot (e.g. running state). */
  pulse?: boolean;
  /** Uppercase the label visually (text content stays verbatim). */
  caps?: boolean;
  className?: string;
}

export function Badge({ tone = 'neutral', children, dot, pulse, caps, className = '' }: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium whitespace-nowrap ${TONE_CLASSES[tone]} ${caps ? 'capitalize' : ''} ${className}`}
    >
      {dot && (
        <span className="relative flex h-1.5 w-1.5">
          {pulse && (
            <span className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-60 bg-current`} />
          )}
          <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-current" />
        </span>
      )}
      {children}
    </span>
  );
}

/** Map a severity label from the backend to a badge tone. */
export function toneForSeverity(severity: string): BadgeTone {
  switch (severity) {
    case 'critical':
      return 'critical';
    case 'high':
      return 'high';
    case 'medium':
      return 'medium';
    case 'low':
      return 'low';
    case 'info':
      return 'info';
    default:
      return 'neutral';
  }
}

/** Map a crowd/density level to a badge tone. */
export function toneForLevel(level: string): BadgeTone {
  switch (level) {
    case 'critical':
      return 'critical';
    case 'high':
      return 'high';
    case 'medium':
      return 'warn';
    case 'low':
      return 'ok';
    case 'none':
      return 'neutral';
    default:
      return 'neutral';
  }
}

export function SeverityBadge({ severity }: { severity: string }) {
  return (
    <Badge tone={toneForSeverity(severity)} caps>
      {severity}
    </Badge>
  );
}

/** Event type labels are shown verbatim (neutral wording, no rewording). */
export function EventTypeBadge({ eventType }: { eventType: string }) {
  return (
    <Badge tone="neutral" className="font-mono">
      {eventType}
    </Badge>
  );
}
