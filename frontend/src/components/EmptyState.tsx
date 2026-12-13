import type { ReactNode } from 'react';
import { IconInfo } from './icons';

export interface EmptyStateProps {
  title: string;
  description?: string;
  icon?: ReactNode;
  /** Optional call-to-action (e.g. a router link styled as a button). */
  action?: ReactNode;
  compact?: boolean;
}

export function EmptyState({ title, description, icon, action, compact = false }: EmptyStateProps) {
  return (
    <div
      className={`flex flex-col items-center justify-center rounded-xl border border-edge bg-canvas/40 text-center ${compact ? 'gap-2 p-6' : 'gap-3 p-10'}`}
    >
      <span className="flex h-10 w-10 items-center justify-center rounded-full bg-panel-hover text-ink-dim">
        {icon ?? <IconInfo size={20} />}
      </span>
      <div>
        <p className={`font-medium text-ink ${compact ? 'text-sm' : 'text-base'}`}>{title}</p>
        {description && <p className="mx-auto mt-1 max-w-md text-xs text-ink-dim">{description}</p>}
      </div>
      {action}
    </div>
  );
}
