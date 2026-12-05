"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { RunItem, jget, jpost } from "@/lib/api";

const STRATEGIES = [
  ["rewoo_react_reflexion", "ReWOO + ReAct + Reflexion（推荐）"],
  ["rewoo_react", "ReWOO + ReAct"],
  ["rewoo", "仅 ReWOO（计划一次执行）"],
  ["react", "仅 ReAct（边想边做）"],
];

export default function HomePage() {
  const router = useRouter();
  const [issue, setIssue] = useState(
    "运行 pytest 时 test_discount_100_at_20 失败：apply_discount(100, 20) 返回 1980.0，但期望 80.0。"
  );
  const [testCmd, setTestCmd] = useState("tests/");
  const [strategy, setStrategy] = useState("rewoo_react_reflexion");
  const [busy, setBusy] = useState(false);
  const [runs, setRuns] = useState<RunItem[]>([]);
  const [err, setErr] = useState("");

  async function refresh() {
    try {
      const d = await jget<{ items: RunItem[] }>("/api/runs");
      setRuns(d.items ?? []);
    } catch (e) {
      setErr(String(e));
    }
  }

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 4000);
    return () => clearInterval(t);
  }, []);

  async function submit() {
    setBusy(true);
    setErr("");
    try {
      const d = await jpost<{ run_id: string }>("/api/runs", {
        issue,
        test_cmd: testCmd,
        strategy,
        routes: ["symbol", "bm25", "vector", "graph"],
      });
      router.push(`/runs/${d.run_id}`);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <h1>发起一次仓库级修改</h1>
      <p className="hint">
        输入 issue 描述与测试命令。Agent 会在 git worktree 里改代码，用测试结果决定是否收工。
      </p>

      <div className="card">
        <div className="field" style={{ marginBottom: 12 }}>
          <span>Issue / 报错描述</span>
          <textarea value={issue} onChange={(e) => setIssue(e.target.value)} />
        </div>
        <div className="row" style={{ alignItems: "flex-end" }}>
          <label className="field">
            <span>测试命令（pytest 目标）</span>
            <input value={testCmd} onChange={(e) => setTestCmd(e.target.value)} />
          </label>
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
                  还没有运行记录。先确保索引已建：python -m repopilot.cli index --full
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
