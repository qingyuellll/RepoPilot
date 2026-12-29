"use client";

import { DragEvent, useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  RunItem,
  UploadResult,
  WorkspaceItem,
  jget,
  jpost,
  uploadWorkspace,
  withWorkspace,
} from "@/lib/api";

const STRATEGIES = [
  ["rewoo_react_reflexion", "ReWOO + ReAct + Reflexion（推荐）"],
  ["rewoo_react", "ReWOO + ReAct"],
  ["rewoo", "仅 ReWOO（计划一次执行）"],
  ["react", "仅 ReAct（边想边做）"],
];

const TARGET_EXAMPLES = [
  "留空：按构建文件自动选择 runner",
  "tests/test_discount.py：pytest 用例文件",
  "com.echo.unit.enums.OrderStatusTest：Java 测试类",
  "svc：Go 包目录",
  "mvn -B test：完整命令",
  "go test ./...：完整命令",
];

type Health = {
  ok: boolean;
  workspace: string;
  repo: string;
  index_version: string | null;
  counts: Record<string, number>;
  tools: string[];
  llm: string;
  sandbox: string;
  auth: boolean;
  workspaces: WorkspaceItem[];
};

type IndexStatus = {
  index_version: string | null;
  indexed_at: string | null;
  heartbeat: number | null;
  watch_active?: boolean;
  last_report: Record<string, unknown> | null;
  verify: {
    consistent?: boolean;
    files_ok?: boolean;
    vectors_ok?: boolean;
    vector_status?: string;
    source?: string;
    parser_backend?: string;
    counts?: Record<string, number>;
    changed?: string[];
    missing?: string[];
    deleted?: string[];
  } | null;
};

type PickedFile = { file: File; path: string };

function fmtStamp(value: string | null | undefined): string {
  if (!value) return "未建立";
  const n = Number(value);
  if (Number.isFinite(n) && n > 1e9) {
    return new Date(n * 1000).toLocaleString("zh-CN", { hour12: false });
  }
  return value;
}

function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function commonRoot(paths: string[]): string {
  if (paths.length === 0) return "";
  const firsts = new Set(paths.map((p) => p.split("/")[0]));
  if (firsts.size === 1 && paths.every((p) => p.includes("/"))) {
    return paths[0].split("/")[0];
  }
  return "";
}

function walkEntry(entry: FileSystemEntry, prefix: string, out: PickedFile[]): Promise<void> {
  return new Promise((resolve) => {
    if (entry.isFile) {
      (entry as FileSystemFileEntry).file(
        (file) => {
          out.push({ file, path: `${prefix}${entry.name}` });
          resolve();
        },
        () => resolve()
      );
      return;
    }
    if (!entry.isDirectory) {
      resolve();
      return;
    }
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    const readBatch = () => {
      reader.readEntries(
        async (batch) => {
          if (batch.length === 0) {
            resolve();
            return;
          }
          for (const child of batch) {
            await walkEntry(child, `${prefix}${entry.name}/`, out);
          }
          readBatch();
        },
        () => resolve()
      );
    };
    readBatch();
  });
}

export default function HomePage() {
  const router = useRouter();
  const [issue, setIssue] = useState("");
  const [testCmd, setTestCmd] = useState("");
  const [strategy, setStrategy] = useState("rewoo_react_reflexion");
  const [busy, setBusy] = useState(false);
  const [runs, setRuns] = useState<RunItem[]>([]);
  const [err, setErr] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [indexStatus, setIndexStatus] = useState<IndexStatus | null>(null);
  const [healthError, setHealthError] = useState("");
  const [rebuilding, setRebuilding] = useState(false);
  const [rebuildMsg, setRebuildMsg] = useState("");
  const [workspace, setWorkspace] = useState("default");
  const [workspaces, setWorkspaces] = useState<WorkspaceItem[]>([]);
  const [picked, setPicked] = useState<PickedFile[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [uploadMsg, setUploadMsg] = useState("");
  const [uploadErr, setUploadErr] = useState("");
  const [dragging, setDragging] = useState(false);
  const dirRef = useRef<HTMLInputElement | null>(null);

  const refreshRuns = useCallback(async (ws: string) => {
    try {
      const d = await jget<{ items: RunItem[] }>(withWorkspace("/api/runs", ws));
      setRuns(d.items ?? []);
    } catch (e) {
      setErr(String(e));
    }
  }, []);

  const refreshHealth = useCallback(async (ws: string) => {
    try {
      const h = await jget<Health>(withWorkspace("/api/health", ws));
      setHealth(h);
      setWorkspaces(h.workspaces ?? []);
      setHealthError("");
    } catch (e) {
      setHealthError(String(e));
      if (ws !== "default") setWorkspace("default");
    }
  }, []);

  const refreshStatus = useCallback(async (ws: string) => {
    try {
      setIndexStatus(await jget<IndexStatus>(withWorkspace("/api/index/status", ws)));
    } catch {
      setIndexStatus(null);
    }
  }, []);

  useEffect(() => {
    const saved = window.localStorage.getItem("repopilot.workspace");
    if (saved) setWorkspace(saved);
  }, []);

  useEffect(() => {
    window.localStorage.setItem("repopilot.workspace", workspace);
    refreshRuns(workspace);
    refreshHealth(workspace);
    refreshStatus(workspace);
    const t = setInterval(() => refreshRuns(workspace), 4000);
    const h = setInterval(() => refreshHealth(workspace), 15000);
    // 索引状态会触发工作区校验扫描，单独按分钟级刷新。
    const s = setInterval(() => refreshStatus(workspace), 60000);
    return () => {
      clearInterval(t);
      clearInterval(h);
      clearInterval(s);
    };
  }, [workspace, refreshRuns, refreshHealth, refreshStatus]);

  async function rebuildIndex() {
    setRebuilding(true);
    setRebuildMsg("");
    try {
      const rep = await jpost<Record<string, unknown>>(
        withWorkspace("/api/index/rebuild?incremental=true", workspace),
        {}
      );
      setRebuildMsg(
        `索引已更新：模式 ${String(rep.mode ?? "-")}，新增 ${String(rep.added ?? 0)}，` +
          `修改 ${String(rep.modified ?? 0)}，删除 ${String(rep.deleted ?? 0)}，` +
          `耗时 ${Number(rep.duration_ms ?? 0).toFixed(0)}ms`
      );
      await refreshHealth(workspace);
      await refreshStatus(workspace);
    } catch (e) {
      setRebuildMsg(String(e));
    } finally {
      setRebuilding(false);
    }
  }

  function acceptFiles(items: PickedFile[]) {
    setUploadErr("");
    setUploadMsg("");
    setPicked(items);
  }

  function onPick(ev: React.ChangeEvent<HTMLInputElement>) {
    const list = Array.from(ev.target.files ?? []).map((file) => ({
      file,
      path: (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name,
    }));
    acceptFiles(list);
  }

  async function onDrop(ev: DragEvent<HTMLDivElement>) {
    ev.preventDefault();
    setDragging(false);
    const entries = Array.from(ev.dataTransfer.items ?? [])
      .map((item) => item.webkitGetAsEntry?.())
      .filter(Boolean) as FileSystemEntry[];
    if (entries.length > 0) {
      const out: PickedFile[] = [];
      for (const entry of entries) await walkEntry(entry, "", out);
      acceptFiles(out);
      return;
    }
    acceptFiles(
      Array.from(ev.dataTransfer.files ?? []).map((file) => ({ file, path: file.name }))
    );
  }

  async function uploadFolder() {
    if (picked.length === 0) {
      setUploadErr("请先选择一个代码文件夹");
      return;
    }
    setUploading(true);
    setUploadPct(0);
    setUploadErr("");
    setUploadMsg("");
    const form = new FormData();
    for (const item of picked) form.append("files", item.file, item.path);
    const root = commonRoot(picked.map((p) => p.path));
    if (root) form.append("name", root);
    try {
      const d: UploadResult = await uploadWorkspace(form, (loaded, total) => {
        setUploadPct(total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0);
      });
      setWorkspaces(d.items ?? []);
      setWorkspace(d.workspace.id);
      setPicked([]);
      if (dirRef.current) dirRef.current.value = "";
      const counts = d.index
        ? `索引 ${String(d.index.symbols ?? 0)} 个符号、${String(d.index.chunks ?? 0)} 个片段`
        : "索引未建成";
      setUploadMsg(
        `已上传“${d.workspace.name}”：${d.workspace.file_count} 个文件，` +
          `${fmtBytes(d.workspace.bytes)}；${counts}` +
          (d.index_error ? `；索引错误：${d.index_error}` : "") +
          (d.workspace.skipped ? `；跳过 ${d.workspace.skipped} 个缓存/超限条目` : "")
      );
      await Promise.all([
        refreshHealth(d.workspace.id),
        refreshStatus(d.workspace.id),
        refreshRuns(d.workspace.id),
      ]);
    } catch (e) {
      setUploadErr(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  }

  async function submit() {
    if (!issue.trim()) {
      setErr("请先填写报错现象");
      return;
    }
    setBusy(true);
    setErr("");
    try {
      const d = await jpost<{ run_id: string }>("/api/runs", {
        issue,
        test_cmd: testCmd,
        strategy,
        routes: ["symbol", "bm25", "vector", "graph"],
        workspace,
      });
      router.push(`/runs/${d.run_id}`);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  }

  const counts = indexStatus?.verify?.counts ?? health?.counts ?? {};
  const indexOk = indexStatus?.verify?.consistent === true;
  const pickedBytes = picked.reduce((sum, item) => sum + item.file.size, 0);
  const pickedRoot = commonRoot(picked.map((p) => p.path));
  const activeWorkspace = workspaces.find((w) => w.id === workspace);

  return (
    <>
      <h1>发起一次仓库级修改</h1>
      <p className="hint">
        上传代码文件夹，填写测试失败或运行报错的现象，点击运行。Agent 在 git worktree
        中定位、修改并用测试结果验证，最后给出原因、方案与完整报告。
      </p>

      <h2>上传代码文件夹</h2>
      <div className="card">
        <div
          className={`dropzone ${dragging ? "active" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          onClick={() => dirRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") dirRef.current?.click();
          }}
        >
          <strong>{dragging ? "松开即可载入文件夹" : "把代码文件夹拖到这里，或点击选择"}</strong>
          <span className="hint" style={{ margin: 0 }}>
            浏览器读取的是文件夹内容；.git、node_modules、虚拟环境等缓存目录与 .env*
            密钥文件会自动跳过，.env.example 保留。
          </span>
          <input
            ref={dirRef}
            type="file"
            multiple
            {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
            onChange={onPick}
            style={{ display: "none" }}
          />
        </div>
        {picked.length > 0 && (
          <p className="mono" style={{ marginBottom: 8 }}>
            待上传：{pickedRoot ? `${pickedRoot}/` : ""}
            {picked.length} 个文件，{fmtBytes(pickedBytes)}
          </p>
        )}
        {uploading && (
          <div className="bar" style={{ marginBottom: 10 }}>
            <span style={{ width: `${uploadPct}%` }} />
          </div>
        )}
        <div className="row" style={{ alignItems: "center" }}>
          <button className="primary" onClick={uploadFolder} disabled={uploading || picked.length === 0}>
            {uploading ? `上传中 ${uploadPct}%` : "上传并建立索引"}
          </button>
          {picked.length > 0 && !uploading && (
            <button onClick={() => acceptFiles([])}>清空选择</button>
          )}
          {uploadMsg && <span className="mono">{uploadMsg}</span>}
          {uploadErr && <span style={{ color: "var(--red)" }}>{uploadErr}</span>}
        </div>
      </div>

      <h2>服务状态</h2>
      <div className="card">
        <div className="row" style={{ alignItems: "flex-end", marginBottom: 12 }}>
          <label className="field">
            <span>当前工作区</span>
            <select value={workspace} onChange={(e) => setWorkspace(e.target.value)}>
              {workspaces.length === 0 && <option value="default">默认仓库</option>}
              {workspaces.map((w) => (
                <option key={w.id} value={w.id}>
                  {w.name}
                  {w.id === "default" ? "（服务配置）" : ` · ${w.file_count ?? "?"} 文件`}
                </option>
              ))}
            </select>
          </label>
          {activeWorkspace && (
            <span className="mono" style={{ paddingBottom: 8 }}>
              {activeWorkspace.repo}
            </span>
          )}
        </div>
        {healthError && (
          <p style={{ color: "var(--red)", margin: 0 }}>
            后端不可达：{healthError}（确认 python -m repopilot.api.main 已在 8000 端口启动）
          </p>
        )}
        {health && (
          <>
            <table>
              <tbody>
                <tr>
                  <th style={{ width: 120 }}>仓库</th>
                  <td className="mono">{health.repo}</td>
                  <th style={{ width: 120 }}>LLM</th>
                  <td>
                    <span className={`pill ${health.llm === "scripted" ? "unavailable_llm" : "ok"}`}>
                      {health.llm || "scripted"}
                    </span>
                  </td>
                </tr>
                <tr>
                  <th>沙箱</th>
                  <td className="mono">{health.sandbox}</td>
                  <th>索引一致性</th>
                  <td>
                    {indexStatus?.verify ? (
                      <span className={`pill ${indexOk ? "ok" : "failed"}`}>
                        {indexOk ? "一致" : "待重建"}
                      </span>
                    ) : (
                      <span className="pill">未知</span>
                    )}
                    <span className="mono" style={{ marginLeft: 8 }}>
                      {fmtStamp(indexStatus?.indexed_at)}
                    </span>
                  </td>
                </tr>
                <tr>
                  <th>索引计数</th>
                  <td colSpan={3} className="mono">
                    {Object.entries(counts).map(([k, v]) => `${k}=${v}`).join("  ") || "暂无"}
                    {indexStatus?.verify?.parser_backend
                      ? `  解析器 ${indexStatus.verify.parser_backend}`
                      : ""}
                  </td>
                </tr>
                <tr>
                  <th>工具</th>
                  <td colSpan={3} className="mono">
                    {(health.tools ?? []).join(", ")}
                  </td>
                </tr>
              </tbody>
            </table>
            <div className="row" style={{ marginTop: 12, alignItems: "center" }}>
              <button onClick={rebuildIndex} disabled={rebuilding}>
                {rebuilding ? "重建中…" : "增量重建索引"}
              </button>
              <button onClick={() => refreshHealth(workspace)}>刷新状态</button>
              {rebuildMsg && <span className="mono">{rebuildMsg}</span>}
            </div>
          </>
        )}
        {!health && !healthError && <p className="hint">正在读取服务状态…</p>}
      </div>

      <h2>新建运行</h2>
      <div className="card">
        <div className="field" style={{ marginBottom: 12 }}>
          <span>报错现象 / 测试失败输出</span>
          <textarea
            value={issue}
            onChange={(e) => setIssue(e.target.value)}
            placeholder="只写看到的现象与期望结果，例如：运行 go test ./... 时 TestX 失败，实际输出与期望值不同。原因交给 Agent 定位。"
          />
        </div>
        <div className="field" style={{ marginBottom: 12 }}>
          <span>测试目标或完整命令（可留空）</span>
          <input
            style={{ width: "100%" }}
            value={testCmd}
            onChange={(e) => setTestCmd(e.target.value)}
            placeholder="留空则按 pom.xml / build.gradle / go.mod / CMakeLists.txt / Makefile / pyproject.toml 自动选择"
          />
          <span className="mono" style={{ lineHeight: 1.7 }}>
            用法：{TARGET_EXAMPLES.join("；")}
          </span>
        </div>
        <div className="row" style={{ alignItems: "flex-end", justifyContent: "space-between" }}>
          <label className="field">
            <span>策略</span>
            <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
              {STRATEGIES.map(([v, label]) => (
                <option key={v} value={v}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <button className="primary" onClick={submit} disabled={busy}>
            {busy ? "提交中…" : "开始运行"}
          </button>
        </div>
        {err && <p className="hint" style={{ color: "var(--red)", marginTop: 10 }}>{err}</p>}
      </div>

      <h2>运行历史</h2>
      <div className="card">
        <table>
          <thead>
            <tr>
              <th>run</th>
              <th>状态</th>
              <th>issue</th>
              <th>trace</th>
            </tr>
          </thead>
          <tbody>
            {runs.length === 0 && (
              <tr>
                <td colSpan={4} className="mono">
                  当前工作区还没有运行记录。确认索引已就绪后，填写报错现象再发起运行。
                </td>
              </tr>
            )}
            {runs.map((r) => (
              <tr key={r.id}>
                <td>
                  <a href={`/runs/${r.id}`}>{r.id}</a>
                </td>
                <td>
                  <span className={`pill ${r.status}`}>{r.status}</span>
                </td>
                <td style={{ maxWidth: 520, overflow: "hidden", textOverflow: "ellipsis" }}>
                  {r.issue?.slice(0, 90)}
                </td>
                <td className="mono">{r.trace_id?.slice(0, 8)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
