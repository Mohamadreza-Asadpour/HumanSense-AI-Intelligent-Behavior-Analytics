import type { ReactNode } from 'react';

export interface StatCardProps {
  label: string;
  value: string | number;
  sub?: string;
  icon?: ReactNode;
  tone?: 'default' | 'accent' | 'violet' | 'ok' | 'warn' | 'danger';
  loading?: boolean;
}

const ICON_TONES: Record<NonNullable<StatCardProps['tone']>, string> = {
  default: 'bg-slate-500/10 text-slate-300',
  accent: 'bg-accent/10 text-accent',
  violet: 'bg-accent-violet/10 text-accent-violet',
  ok: 'bg-emerald-500/10 text-emerald-300',
  warn: 'bg-amber-500/10 text-amber-300',
  danger: 'bg-red-500/10 text-red-300',
};

const VALUE_TONES: Record<NonNullable<StatCardProps['tone']>, string> = {
  default: 'text-ink',
  accent: 'text-accent',
  violet: 'text-accent-violet',
  ok: 'text-emerald-300',
  warn: 'text-amber-300',
  danger: 'text-red-300',
};

export function StatCard({ label, value, sub, icon, tone = 'default', loading = false }: StatCardProps) {
  if (loading) {
    return (
      <div className="rounded-xl border border-edge bg-panel p-5 shadow-sm" aria-hidden="true">
        <div className="flex items-center justify-between">
          <div className="h-3 w-24 animate-pulse rounded bg-panel-hover" />
          <div className="h-8 w-8 animate-pulse rounded-lg bg-panel-hover" />
        </div>
        <div className="mt-3 h-7 w-20 animate-pulse rounded bg-panel-hover" />
        <div className="mt-2 h-3 w-28 animate-pulse rounded bg-panel-hover" />
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-edge bg-panel p-5 shadow-sm transition-colors duration-150">
      <div className="flex items-start justify-between gap-3">
        <p className="text-xs font-medium uppercase tracking-wide text-ink-dim">{label}</p>
        {icon && (
          <span className={`flex h-8 w-8 items-center justify-center rounded-lg ${ICON_TONES[tone]}`}>
            {icon}
          </span>
        )}
      </div>
      <p className={`tnum mt-2 text-2xl font-semibold leading-none ${VALUE_TONES[tone]}`}>{value}</p>
      {sub && <p className="mt-2 text-xs text-ink-faint">{sub}</p>}
    </div>
  );
}
