// 浏览器请求同源 /api/proxy；后端地址与 token 由服务端 proxy 注入。
// 部署时只需要设置 REPOPILOT_API 与 REPOPILOT_API_TOKEN（Next 服务端变量）。
export const API = "/api/proxy";

export function apiUrl(path: string): string {
  return `${API}${path}`;
}

export function withWorkspace(path: string, workspace?: string): string {
  if (!workspace || workspace === "default") return path;
  return `${path}${path.includes("?") ? "&" : "?"}workspace=${encodeURIComponent(workspace)}`;
}

export type WorkspaceItem = {
  id: string;
  name: string;
  repo: string;
  created: number | null;
  file_count: number | null;
  bytes: number | null;
  index_version: string | null;
};

export type UploadResult = {
  workspace: {
    id: string;
    name: string;
    file_count: number;
    bytes: number;
    skipped: number;
    repo: string;
  };
  index: Record<string, unknown> | null;
  index_error: string;
  items: WorkspaceItem[];
};

export function uploadWorkspace(
  form: FormData,
  onProgress?: (loaded: number, total: number) => void
): Promise<UploadResult> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", apiUrl("/api/workspaces"));
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) onProgress(ev.loaded, ev.total);
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as UploadResult);
        } catch {
          reject(new Error("上传响应无法解析"));
        }
      } else {
        reject(new Error(`上传失败 ${xhr.status}：${xhr.responseText.slice(0, 500)}`));
      }
    };
    xhr.onerror = () => reject(new Error("上传网络错误"));
    xhr.send(form);
  });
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
