// 浏览器请求同源 /api/proxy；后端地址与 token 由服务端 proxy 注入。
// 部署时只需要设置 REPOPILOT_API 与 REPOPILOT_API_TOKEN（Next 服务端变量）。
export const API = "/api/proxy";

export function apiUrl(path: string): string {
  return `${API}${path}`;
}

export async function jget<T>(path: string): Promise<T> {
  const r = await fetch(apiUrl(path), { cache: "no-store" });
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return (await r.json()) as T;
}

export async function jpost<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(apiUrl(path), {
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
