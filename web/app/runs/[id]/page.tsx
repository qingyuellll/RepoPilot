"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useParams } from "next/navigation";
import { Hit, ToolEvent, apiUrl, fmtTime, jget, jpost } from "@/lib/api";

type RunDetail = {
  id: string;
  status: string;
  issue: string;
  test_cmd: string;
  trace_id: string;
  state: Record<string, unknown>;
  patch: string;
};

function diffLines(patch: string) {
  return patch.split("\n").map((line, i) => {
    const cls = line.startsWith("+") && !line.startsWith("+++") ? "add"
      : line.startsWith("-") && !line.startsWith("---") ? "del" : "";
    return <div key={i} className={cls}>{line || " "}</div>;
  });
}

export default function RunPage() {
  const params = useParams<{ id: string }>();
  const runId = params?.id ?? "";
  const [events, setEvents] = useState<ToolEvent[]>([]);
  const [run, setRun] = useState<RunDetail | null>(null);
  const [spans, setSpans] = useState<Record<string, unknown>[]>([]);
  const [approving, setApproving] = useState(false);
  const [approveError, setApproveError] = useState("");
  const esRef = useRef<EventSource | null>(null);

  // SSE：断线自动重连时用 Last-Event-ID 续上，不重复渲染
  useEffect(() => {
    if (!runId) return;
    const es = new EventSource(apiUrl(`/api/runs/${runId}/events?since=0`));
    esRef.current = es;
    const push = (ev: MessageEvent) => {
      try {
        const data = JSON.parse(ev.data) as ToolEvent;
        setEvents((prev) => (prev.some((e) => e.seq === data.seq) ? prev : [...prev, data]));
      } catch { /* ignore keep-alive */ }
    };
    ["stage", "evidence", "candidate", "plan", "tool", "proposed", "sbfl", "verify",
     "done", "index", "warn", "error", "awaiting_approval", "handoff"].forEach((t) =>
      es.addEventListener(t, push as EventListener)
    );
    es.addEventListener("end", () => es.close());
    es.onerror = () => { /* 浏览器自动重连 */ };
    return () => es.close();
  }, [runId]);

  useEffect(() => {
    if (!runId) return;
    const tick = async () => {
      try {
        const d = await jget<RunDetail>(`/api/runs/${runId}`);
        setRun(d);
        if (d.trace_id) {
          const tr = await jget<{ spans: Record<string, unknown>[] }>(`/api/traces/${d.trace_id}`);
          setSpans(tr.spans ?? []);
        }
      } catch { /* 运行尚未落库 */ }
    };
    tick();
    const t = setInterval(tick, 3000);
    return () => clearInterval(t);
  }, [runId]);

  const candidates: Hit[] = useMemo(
    () => ((run?.state?.candidates as Hit[]) ?? []),
    [run]
  );
  const pendingPatch = useMemo(
    () => String(run?.state?.pending_patch ?? ""),
    [run]
  );
  const pendingFiles = useMemo(
    () => ((run?.state?.pending_files as string[]) ?? []),
    [run]
  );

  const approve = async () => {
    setApproving(true);
    setApproveError("");
    try {
      await jpost(`/api/runs/${runId}/approve`, {});
    } catch (e) {
      setApproveError(e instanceof Error ? e.message : String(e));
    } finally {
      setApproving(false);
    }
  };

  return (
    <>
      <h1>
        轨迹回放 <span className="mono">{runId}</span>{" "}
        {run && <span className={`pill ${run.status}`}>{run.status}</span>}
      </h1>
      <p className="hint">{run?.issue}</p>

      {(run?.status === "unavailable_llm" || String(run?.state?.llm) === "scripted") && (
        <div className="card" style={{ borderColor: "var(--red)", background: "var(--red-soft)" }}>
          <p style={{ margin: 0, color: "var(--red)", fontWeight: 500 }}>
            未接入 LLM：本次只验证了定位与验证链路，不会产出代码修复。请配置 REPOPILOT_LLM_API_KEY 后重跑。
          </p>
        </div>
      )}

      {run?.status === "waiting_approval" && (
        <div className="card">
          <p className="hint" style={{ margin: 0 }}>
            已暂停在写操作前，等待人工审批（interrupt_before=apply）。
          </p>
          {pendingFiles.length > 0 && (
            <p className="mono" style={{ fontSize: 12 }}>
              待写入：{pendingFiles.join(", ")}
            </p>
          )}
          {pendingPatch && (
            <>
              <h2>待审批补丁</h2>
              <div className="diff" style={{ maxHeight: 240, overflow: "auto" }}>
                {diffLines(pendingPatch)}
              </div>
            </>
          )}
          {!pendingPatch && (
            <p className="hint">当前没有已提出的补丁，批准后只会继续只读探索与验证。</p>
          )}
          <button className="primary" disabled={approving} onClick={approve}>
            {approving ? "提交中…" : "批准并继续"}
          </button>
          {approveError && (
            <p style={{ color: "var(--red)", marginBottom: 0 }}>{approveError}</p>
          )}
        </div>
      )}

      <div className="grid2">
        <div>
          <h2>事件流（SSE）</h2>
          <div className="card" style={{ maxHeight: 560, overflow: "auto" }}>
            <ul className="timeline">
              {events.map((e) => (
                <li key={e.seq}>
                  <span className="t">{fmtTime(e.ts)}</span>
                  <span className="k">{e.type}</span>
                  <span className="v">{JSON.stringify(e.payload).slice(0, 600)}</span>
                </li>
              ))}
              {events.length === 0 && (
                <li>
                  <span className="t">--</span>
                  <span className="k">wait</span>
                  <span className="v">等待事件…（确认 API 已在 8000 端口启动）</span>
                </li>
              )}
            </ul>
          </div>
        </div>

        <div>
          <h2>候选文件（按融合分）</h2>
          <div className="card">
            <table>
              <thead>
                <tr>
                  <th>文件</th>
                  <th>分数</th>
                  <th>命中路</th>
                </tr>
              </thead>
              <tbody>
                {candidates.map((c) => (
                  <tr key={c.file}>
                    <td className="mono">{c.file}</td>
                    <td>{c.score.toFixed(4)}</td>
                    <td>
                      {c.routes.map((r) => (
                        <span key={r} className="pill" style={{ marginRight: 4 }}>{r}</span>
                      ))}
                    </td>
                  </tr>
                ))}
                {candidates.length === 0 && (
                  <tr>
                    <td colSpan={3} className="mono">还没跑到 locate 阶段</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <h2>Trace（span 树）</h2>
          <div className="card" style={{ maxHeight: 280, overflow: "auto" }}>
            <ul className="timeline">
              {spans.map((s, i) => (
                <li key={i}>
                  <span className="t">{String(s.duration_ms ?? "")}ms</span>
                  <span className="k">
                    {"  ".repeat(Number(s.depth ?? 0))}
                    {String(s.name ?? "")}
                  </span>
                  <span className="v">{String(s.status ?? "")}</span>
                </li>
              ))}
              {spans.length === 0 && <li><span className="t">--</span><span className="k">trace</span><span className="v">暂无</span></li>}
            </ul>
          </div>
        </div>
      </div>

      <h2>补丁</h2>
      <div className="diff">
        {run?.patch || pendingPatch
          ? diffLines(run?.patch || pendingPatch)
          : "(尚无补丁)"}
      </div>
    </>
  );
}
