import { ApiError, errorMessage } from '../api/client';
import { IconAlert, IconRefresh } from './icons';

export interface ErrorStateProps {
  /** The caught error (message is shown as detail). */
  error?: unknown;
  /** Overrides the default heading. */
  title?: string;
  onRetry?: () => void;
  /** Compact variant for embedding inside cards. */
  compact?: boolean;
}

export function ErrorState({ error, title = 'Backend unavailable', onRetry, compact = false }: ErrorStateProps) {
  let detail = errorMessage(error);
  if (error instanceof ApiError && error.status === 0) {
    detail = 'The request could not reach the backend on localhost:8000.';
  }

  return (
    <div
      className={`flex flex-col items-center justify-center rounded-xl border border-red-500/30 bg-red-500/5 text-center ${compact ? 'gap-2 p-5' : 'gap-3 p-8'}`}
      role="alert"
    >
      <span className={compact ? 'text-red-300' : 'text-red-300'}>
        <IconAlert size={compact ? 20 : 28} />
      </span>
      <div>
        <p className={`font-semibold text-red-300 ${compact ? 'text-sm' : 'text-base'}`}>{title}</p>
        <p className="mx-auto mt-1 max-w-md text-xs text-ink-dim">{detail}</p>
      </div>
      {onRetry && (
        <button type="button" className="btn btn-danger mt-1" onClick={onRetry}>
          <IconRefresh size={15} />
          Retry
        </button>
      )}
    </div>
  );
}
