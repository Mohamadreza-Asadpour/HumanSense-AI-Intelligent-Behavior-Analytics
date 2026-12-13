export interface SpinnerProps {
  size?: number;
  className?: string;
}

export function Spinner({ size = 20, className = '' }: SpinnerProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      className={`animate-spin text-accent ${className}`}
      aria-label="Loading"
      role="status"
    >
      <circle cx="12" cy="12" r="9" stroke="#1E2A3A" strokeWidth="2.5" />
      <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
    </svg>
  );
}

export interface SkeletonProps {
  className?: string;
}

/** Pulsing gray placeholder block. */
export function Skeleton({ className = '' }: SkeletonProps) {
  return <div className={`animate-pulse rounded bg-panel-hover ${className}`} aria-hidden="true" />;
}
