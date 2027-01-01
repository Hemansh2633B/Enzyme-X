// Typed API client for the Enzyme-X backend.
// All calls use relative URLs so the app works behind any preview proxy.

export interface Page<T> {
  total: number | null;
  limit: number;
  offset: number;
  items: T[];
}

/**
 * A failed API call, with the machine-readable parts the backend now returns:
 * `code`, `hint` and `request_id` sit beside `detail`, so the UI can show a remediation
 * sentence instead of guessing one from a status code.
 */
export class ApiError extends Error {
  readonly status: number;
  readonly path: string;
  readonly code: string | null;
  readonly hint: string | null;
  readonly requestId: string | null;

  constructor(path: string, status: number, detail: string, extra: { code?: unknown; hint?: unknown; request_id?: unknown }) {
    super(`${path} -> HTTP ${status}: ${detail}`);
    this.name = "ApiError";
    this.path = path;
    this.status = status;
    this.code = typeof extra.code === "string" ? extra.code : null;
    this.hint = typeof extra.hint === "string" && extra.hint.trim() ? extra.hint : null;
    this.requestId = typeof extra.request_id === "string" ? extra.request_id : null;
  }
}

/** The remediation sentence the server attached to a failure, if any. */
export function errorHint(error: unknown): string | null {
  return error instanceof ApiError ? error.hint : null;
}

/** A short, human classification of a failure, used as the badge on the error box. */
export function errorKind(error: unknown): string {
  if (!(error instanceof ApiError)) return "Network";
  if (error.status === 401 || error.status === 403) return "Not allowed";
  if (error.status === 404) return "Missing";
  if (error.status === 422) return "Invalid request";
  if (error.status === 429) return "Rate limited";
  if (error.status >= 500) return "Server error";
  return `HTTP ${error.status}`;
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (!res.ok) throw await errorFrom(res, path);
  return (await res.json()) as T;
}

export async function apiPost<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw await errorFrom(res, path);
  return (await res.json()) as T;
}

async function errorFrom(res: Response, path: string): Promise<ApiError> {
  try {
    const data = (await res.json()) as {
      detail?: unknown;
      code?: unknown;
      hint?: unknown;
      request_id?: unknown;
    };
    const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data);
    return new ApiError(path, res.status, detail, data);
  } catch {
    return new ApiError(path, res.status, res.statusText || "no response body", {});
  }
}

export function qs(params: Record<string, string | number | boolean | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") search.set(key, String(value));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}

// Normalize the backend's page envelope (and tolerate bare arrays).
export function asItems<T>(data: unknown): T[] {
  if (Array.isArray(data)) return data as T[];
  if (data && typeof data === "object") {
    const record = data as Record<string, unknown>;
    if (Array.isArray(record.items)) return record.items as T[];
    if (Array.isArray(record.results)) return record.results as T[];
    if (Array.isArray(record.data)) return record.data as T[];
    if (Array.isArray(record.candidates)) return record.candidates as T[];
  }
  return [];
}

export function asTotal(data: unknown, fallback: number): number {
  if (data && typeof data === "object") {
    const record = data as Record<string, unknown>;
    if (typeof record.total === "number") return record.total;
    if (typeof record.count === "number") return record.count;
  }
  return fallback;
}

export function fmt(value: unknown, digits = 3): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return String(value);
    return Number.isInteger(value) ? String(value) : value.toFixed(digits).replace(/0+$/, "").replace(/\.$/, "");
  }
  return String(value);
}

export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const text = String(reader.result ?? "");
      resolve(text.includes(",") ? text.split(",").slice(1).join(",") : text);
    };
    reader.onerror = () => reject(new Error("Could not read file"));
    reader.readAsDataURL(file);
  });
}
