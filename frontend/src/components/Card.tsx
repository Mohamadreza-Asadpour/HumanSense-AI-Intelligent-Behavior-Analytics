import type { ReactNode } from 'react';

export interface CardProps {
  children: ReactNode;
  className?: string;
  /** Cards use p-5 by default; pass false for flush media containers. */
  pad?: boolean;
}

export function Card({ children, className = '', pad = true }: CardProps) {
  return (
    <div
      className={`rounded-xl border border-edge bg-panel shadow-sm ${pad ? 'p-5' : ''} ${className}`}
    >
      {children}
    </div>
  );
}

export interface CardTitleProps {
  children: ReactNode;
  /** Optional content rendered on the right side of the title row. */
  right?: ReactNode;
}

export function CardTitle({ children, right }: CardTitleProps) {
  return (
    <div className="mb-4 flex items-center justify-between gap-3">
      <h2 className="text-xs font-semibold uppercase tracking-wider text-ink-dim">
        {children}
      </h2>
      {right}
    </div>
  );
}
