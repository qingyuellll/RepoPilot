export const API = process.env.NEXT_PUBLIC_API ?? "http://127.0.0.1:8000";

export async function jget<T>(path: string): Promise<T> {
  const r = await fetch(`${API}${path}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return (await r.json()) as T;
}

export async function jpost<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${path} -> ${r.status} ${await r.text()}`);
  return (await r.json()) as T;
}

export type ToolEvent = {
  seq: number;
  type: string;
  ts: number;
  payload: Record<string, unknown>;
};

export type RunItem = {
  id: string;
  repo: string;
  issue: string;
  status: string;
  created: number;
  trace_id: string;
};

export type Hit = { file: string; score: number; routes: string[]; symbols: string[] };

export function fmtTime(ts: number): string {
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString("zh-CN", { hour12: false });
}
