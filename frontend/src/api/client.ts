import type { ApiErrorBody } from './types';

/**
 * Error thrown by every failed request made through `request<T>`.
 * `status === 0` means the request never reached the backend
 * (network failure or timeout).
 */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string | number | null;
  readonly details: Record<string, unknown> | null;

  constructor(message: string, status: number, body: ApiErrorBody | null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = body ? body.code : null;
    this.details = body ? body.details : null;
  }
}

const DEFAULT_TIMEOUT_MS = 15_000;

export interface RequestOptions extends RequestInit {
  /** Abort the request if it takes longer than this. Defaults to 15s. */
  timeoutMs?: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function toErrorBody(parsed: Record<string, unknown>): ApiErrorBody {
  const code =
    typeof parsed.code === 'string' || typeof parsed.code === 'number'
      ? parsed.code
      : 'unknown';
  const message = typeof parsed.message === 'string' ? parsed.message : '';
  const details = isRecord(parsed.details) ? parsed.details : null;
  return { code, message, details };
}

async function parseErrorBody(response: Response): Promise<ApiErrorBody | null> {
  try {
    const parsed: unknown = await response.json();
    return isRecord(parsed) ? toErrorBody(parsed) : null;
  } catch {
    return null;
  }
}

/**
 * Typed fetch wrapper. `path` is relative ('' base URL) and goes through the
 * Vite dev proxy (`/api` and `/ws` -> http://localhost:8000). Throws
 * `ApiError` for every non-2xx response, network failure and timeout.
 */
export async function request<T>(path: string, init: RequestOptions = {}): Promise<T> {
  const { timeoutMs = DEFAULT_TIMEOUT_MS, headers, body, ...rest } = init;

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  const finalHeaders = new Headers(headers);
  const hasBody = body !== undefined && body !== null;
  if (hasBody && !(body instanceof FormData) && !finalHeaders.has('Content-Type')) {
    finalHeaders.set('Content-Type', 'application/json');
  }

  let response: Response;
  try {
    response = await fetch(path, {
      ...rest,
      headers: finalHeaders,
      body,
      signal: controller.signal,
    });
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError';
    throw new ApiError(
      aborted
        ? `Request to ${path} timed out after ${timeoutMs} ms`
        : `Network error contacting ${path} — backend unreachable`,
      0,
      null,
    );
  } finally {
    window.clearTimeout(timer);
  }

  if (!response.ok) {
    const errorBody = await parseErrorBody(response);
    const message =
      errorBody && errorBody.message
        ? errorBody.message
        : `Request failed with status ${response.status}`;
    throw new ApiError(message, response.status, errorBody);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  const text = await response.text();
  if (!text) {
    return undefined as T;
  }
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError(`Invalid JSON in response from ${path}`, response.status, null);
  }
}

export function get<T>(path: string): Promise<T> {
  return request<T>(path, { method: 'GET' });
}

export function post<T>(path: string, payload?: unknown): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    body: payload === undefined ? undefined : JSON.stringify(payload),
  });
}

export function patch<T>(path: string, payload: unknown): Promise<T> {
  return request<T>(path, { method: 'PATCH', body: JSON.stringify(payload) });
}

export function del<T>(path: string): Promise<T> {
  return request<T>(path, { method: 'DELETE' });
}

/** POST a multipart form (video upload). Long timeout for large files. */
export function upload<T>(path: string, form: FormData): Promise<T> {
  return request<T>(path, { method: 'POST', body: form, timeoutMs: 120_000 });
}

/** Human-readable message for any thrown value. */
export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    return err.status === 0 ? err.message : `${err.message} (HTTP ${err.status})`;
  }
  if (err instanceof Error) {
    return err.message;
  }
  return 'Unexpected error';
}
