// Typed API client for the Enzyme-X backend.
// All calls use relative URLs so the app works behind any preview proxy.

export interface Page<T> {
  total: number | null;
  limit: number;
  offset: number;
  items: T[];
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (!res.ok) throw new Error(await errorText(res, path));
  return (await res.json()) as T;
}

export async function apiPost<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await errorText(res, path));
  return (await res.json()) as T;
}

async function errorText(res: Response, path: string): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: unknown };
    const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data);
    return `${path} -> HTTP ${res.status}: ${detail}`;
  } catch {
    return `${path} -> HTTP ${res.status}`;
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
