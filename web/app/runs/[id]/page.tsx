"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useParams } from "next/navigation";
import { Hit, ToolEvent, apiUrl, fmtTime, jget, jpost } from "@/lib/api";

type TestRun = { log: string; ok: boolean; kind: string };

type PlanStep = {
  id?: number;
  file?: string;
  lang?: string;
  intent?: string;
  expect?: string;
};

type Plan = { root_cause?: string; steps?: PlanStep[] };

type RunDetail = {
  id: string;
  status: string;
  issue: string;
  test_cmd: string;
  trace_id: string;
  state: Record<string, unknown>;
  patch: string;
  workspace?: string;
  created?: number;
};

function diffLines(patch: string) {
  return patch.split("\n").map((line, i) => {
    const cls = line.startsWith("+") && !line.startsWith("+++") ? "add"
      : line.startsWith("-") && !line.startsWith("---") ? "del" : "";
    return <div key={i} className={cls}>{line || " "}</div>;
  });
}

function patchedFiles(patch: string): string[] {
  const out = new Set<string>();
  for (const line of patch.split("\n")) {
    if (!line.startsWith("+++ ") && !line.startsWith("--- ")) continue;
    const raw = line.slice(4).trim().split("\t")[0];
    if (!raw || raw === "/dev/null") continue;
    out.add(raw.replace(/^[ab]\//, ""));
  }
  return [...out];
}

export default function RunPage() {
  const params = useParams<{ id: string }>();
  const runId = params?.id ?? "";
  const [events, setEvents] = useState<ToolEvent[]>([]);
  const [run, setRun] = useState<RunDetail | null>(null);
  const [spans, setSpans] = useState<Record<string, unknown>[]>([]);
  const [approving, setApproving] = useState(false);
  const [approveError, setApproveError] = useState("");
  const [copied, setCopied] = useState(false);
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
     "done", "index", "warn", "error", "awaiting_approval", "handoff", "languages"].forEach((t) =>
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

  const state = run?.state ?? {};
  const candidates: Hit[] = useMemo(
    () => ((state.candidates as Hit[]) ?? []),
    [state]
  );
  const languages = useMemo(() => (state.languages as string[]) ?? [], [state]);
  const languageGroups = useMemo(
    () => (state.language_groups as Record<string, string[]>) ?? {},
    [state]
  );
  const languageNotes = useMemo(
    () => (state.language_notes as string[]) ?? [],
    [state]
  );
  const testRuns = useMemo(() => (state.test_runs as TestRun[]) ?? [], [state]);
  const planNotes = useMemo(() => (state.notes as string[]) ?? [], [state]);
  const pendingActions = useMemo(
    () =>
      (state.pending_actions as {
        kind?: string;
        tool?: string;
        lang?: string;
        patch?: string;
        args?: Record<string, unknown>;
      }[]) ?? [],
    [state]
  );
  const pendingPatch = useMemo(
    () => String(state.pending_patch ?? ""),
    [state]
  );
  const pendingFiles = useMemo(
    () => ((state.pending_files as string[]) ?? []),
    [state]
  );
  const applyError = String(state.apply_error ?? "");
  const giveUp = String(state.give_up ?? "");
  const patch = run?.patch || pendingPatch;
  const latestTest = testRuns[testRuns.length - 1];
  const plan = useMemo(() => (state.plan as Plan) ?? {}, [state]);
  const planSteps = plan.steps ?? [];
  const rootCause = String(plan.root_cause ?? "");
  const changedFiles = useMemo(() => patchedFiles(patch), [patch]);

  const buildReport = () => {
    const lines: string[] = [
      "# RepoPilot 修复报告",
      "",
      `- run: ${runId}`,
      `- 工作区: ${run?.workspace ?? "default"}`,
      `- 状态: ${run?.status ?? "loading"}`,
      `- 测试命令: ${run?.test_cmd || "（自动选择）"}`,
      `- 跟踪: ${run?.trace_id ?? "-"}`,
      "",
      "## 1. 报错现象",
      "",
      run?.issue || "（无）",
      "",
      "## 2. 定位结果",
      "",
      ...(candidates.length
        ? candidates
            .slice(0, 8)
            .map((c) => `- ${c.file}（融合分 ${c.score.toFixed(4)}；${c.routes.join("/")}）`)
        : ["- 尚未产出候选文件"]),
      "",
      "## 3. 原因分析",
      "",
      rootCause || "（尚未产出根因结论）",
      "",
      "## 4. 修复方案",
      "",
      ...(planSteps.length
        ? planSteps.map(
            (s, i) =>
              `${s.id ?? i + 1}. ${s.file ?? "-"} [${s.lang ?? "-"}]：${s.intent ?? "-"}` +
              (s.expect ? `；预期：${s.expect}` : "")
          )
        : ["（尚未产出计划）"]),
      "",
      "## 5. 修改内容",
      "",
      changedFiles.length ? `改动文件：${changedFiles.join(", ")}` : "（尚无改动）",
      "",
      patch ? "```diff\n" + patch + "\n```" : "",
      "",
      "## 6. 验证结果",
      "",
      ...(testRuns.length
        ? testRuns.map(
            (t, i) => `- 第 ${i + 1} 次（${t.kind}）：${t.ok ? "通过" : "失败"}`
          )
        : ["- 尚未执行验证"]),
      "",
      ...testRuns.map(
        (t, i) => `### 验证日志 ${i + 1}\n\n\`\`\`\n${t.log || "(空)"}\n\`\`\``
      ),
      "",
      "## 7. 思考与复盘",
      "",
      ...(planNotes.length ? planNotes.map((n) => `- ${n}`) : ["- （暂无）"]),
      "",
      "## 8. 结论",
      "",
      applyError ? `- 补丁应用失败：${applyError}` : "",
      giveUp ? `- 终止原因：${giveUp}` : "",
      `- 最终状态：${run?.status ?? "loading"}`,
      "",
    ];
    return lines.join("\n");
  };

  const downloadReport = () => {
    const blob = new Blob([buildReport()], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${runId}-report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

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

  const copyPatch = async () => {
    try {
      await navigator.clipboard.writeText(patch);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  const downloadPatch = () => {
    const blob = new Blob([patch], { type: "text/x-patch" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${runId}.patch`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <>
      <h1>
        轨迹回放 <span className="mono">{runId}</span>{" "}
        {run && <span className={`pill ${run.status}`}>{run.status}</span>}
      </h1>
      <p className="hint">{run?.issue}</p>

      {languages.length > 0 && (
        <div className="card">
          <div className="row" style={{ alignItems: "center" }}>
            <span className="mono">检测到的语言</span>
            {languages.map((lang) => (
              <span key={lang} className="pill ok">
                {lang} · {(languageGroups[lang] ?? []).length} 个候选
              </span>
            ))}
          </div>
          {languageNotes.length > 0 && (
            <ul className="timeline" style={{ marginTop: 8 }}>
              {languageNotes.map((note) => (
                <li key={note}>
                  <span className="t">lang</span>
                  <span className="k">runner</span>
                  <span className="v">{note}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {(run?.status === "unavailable_llm" || String(state.llm) === "scripted") && (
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
          {pendingActions.length > 0 && (
            <table style={{ marginTop: 8 }}>
              <thead>
                <tr>
                  <th>序号</th>
                  <th>动作</th>
                  <th>语言</th>
                  <th>目标</th>
                </tr>
              </thead>
              <tbody>
                {pendingActions.map((a, i) => (
                  <tr key={i}>
                    <td>{i + 1}</td>
                    <td>{a.kind === "patch" ? "apply_patch" : String(a.tool ?? "-")}</td>
                    <td>{String(a.lang ?? "-")}</td>
                    <td className="mono">
                      {a.kind === "patch"
                        ? `${(a.patch ?? "").split("\n")[0] || "补丁"}`
                        : JSON.stringify(a.args ?? {}).slice(0, 120)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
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
          {!pendingPatch && pendingActions.length === 0 && (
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

      {(applyError || giveUp) && (
        <div className="card" style={{ borderColor: "var(--red)", background: "var(--red-soft)" }}>
          {applyError && (
            <p style={{ margin: 0, color: "var(--red)" }}>补丁应用失败：{applyError}</p>
          )}
          {giveUp && (
            <p style={{ margin: 0, color: "var(--red)" }}>运行终止：{giveUp}</p>
          )}
        </div>
      )}

      <h2>修复报告</h2>
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between", alignItems: "center" }}>
          <span className="hint" style={{ margin: 0 }}>
            报告按“现象 → 定位 → 原因 → 方案 → 修改 → 验证 → 复盘”组织，可下载为 Markdown。
          </span>
          <button onClick={downloadReport} disabled={!run}>下载报告 .md</button>
        </div>
        <dl className="kv" style={{ marginTop: 12 }}>
          <dt>运行状态</dt>
          <dd>{run?.status ?? "读取中"}</dd>
          <dt>工作区</dt>
          <dd className="mono">{run?.workspace ?? "default"}</dd>
          <dt>原因结论</dt>
          <dd>{rootCause || "尚未产出，查看下方事件流与复盘记录"}</dd>
          <dt>改动文件</dt>
          <dd className="mono">
            {changedFiles.length ? changedFiles.join(", ") : "尚无改动"}
          </dd>
          <dt>验证</dt>
          <dd>
            {latestTest
              ? `${latestTest.ok ? "通过" : "失败"}（${latestTest.kind}，共 ${testRuns.length} 次）`
              : "尚未执行验证"}
          </dd>
        </dl>

        <h2 style={{ marginTop: 18 }}>1. 报错现象</h2>
        <p style={{ margin: 0, whiteSpace: "pre-wrap" }}>{run?.issue || "（无）"}</p>

        <h2>2. 定位结果</h2>
        <table className="report-table">
          <thead>
            <tr>
              <th>文件</th>
              <th>融合分</th>
              <th>命中路</th>
            </tr>
          </thead>
          <tbody>
            {candidates.slice(0, 8).map((c) => (
              <tr key={c.file}>
                <td className="mono">{c.file}</td>
                <td>{c.score.toFixed(4)}</td>
                <td>{c.routes.join(" / ")}</td>
              </tr>
            ))}
            {candidates.length === 0 && (
              <tr>
                <td colSpan={3} className="mono">尚未产出候选文件</td>
              </tr>
            )}
          </tbody>
        </table>

        <h2>3. 修复方案</h2>
        {planSteps.length === 0 ? (
          <p className="hint">尚未产出计划。</p>
        ) : (
          <table className="report-table">
            <thead>
              <tr>
                <th>步骤</th>
                <th>文件</th>
                <th>语言</th>
                <th>意图</th>
                <th>预期</th>
              </tr>
            </thead>
            <tbody>
              {planSteps.map((s, i) => (
                <tr key={i}>
                  <td>{s.id ?? i + 1}</td>
                  <td className="mono">{s.file ?? "-"}</td>
                  <td>{s.lang ?? "-"}</td>
                  <td>{s.intent ?? "-"}</td>
                  <td>{s.expect ?? "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        <h2>4. 修改与验证</h2>
        <p className="mono" style={{ marginTop: 0 }}>
          {changedFiles.length ? `改动文件：${changedFiles.join(", ")}` : "尚无改动"}
        </p>
        <p style={{ marginTop: 0 }}>
          {latestTest
            ? `最近一次验证${latestTest.ok ? "通过" : "失败"}（${latestTest.kind}），共 ${testRuns.length} 次。完整日志见下方“测试结果”。`
            : "尚未执行验证。"}
        </p>

        <h2>5. 思考与复盘</h2>
        {planNotes.length === 0 ? (
          <p className="hint">暂无复盘记录。</p>
        ) : (
          <ul className="timeline">
            {planNotes.map((note, i) => (
              <li key={i}>
                <span className="t">{i + 1}</span>
                <span className="k">note</span>
                <span className="v">{note}</span>
              </li>
            ))}
          </ul>
        )}
      </div>

      <h2>
        测试结果{" "}
        {latestTest && (
          <span className={`pill ${latestTest.ok ? "ok" : "failed"}`}>
            {latestTest.ok ? "passed" : "failed"} · {latestTest.kind}
          </span>
        )}
      </h2>
      <div className="card">
        {testRuns.length === 0 && <p className="hint">还没跑到 verify 阶段</p>}
        {testRuns.map((t, i) => (
          <details key={i} open={i === testRuns.length - 1}>
            <summary className="mono" style={{ cursor: "pointer" }}>
              第 {i + 1} 次验证：{t.ok ? "通过" : "失败"} · kind={t.kind}
            </summary>
            <pre className="log">{t.log || "(空日志)"}</pre>
          </details>
        ))}
      </div>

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
      <div className="row" style={{ marginBottom: 8 }}>
        <button onClick={copyPatch} disabled={!patch}>
          {copied ? "已复制" : "复制补丁"}
        </button>
        <button onClick={downloadPatch} disabled={!patch}>
          下载 .patch
        </button>
        <span className="mono">{patch ? `${patch.split("\n").length} 行` : "尚无补丁"}</span>
      </div>
      <div className="diff">
        {patch ? diffLines(patch) : "(尚无补丁)"}
      </div>
    </>
  );
}
