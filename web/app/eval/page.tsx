"use client";

import { useEffect, useState } from "react";
import { jget, jpost } from "@/lib/api";

type LadderRow = {
  "hit@1": number;
  "hit@3": number;
  "hit@5": number;
  mrr: number;
  n: number;
};

type Payload = {
  available?: boolean;
  generated_at?: string;
  dataset?: string;
  cases?: number;
  retrieval_ladder?: Record<string, LadderRow>;
  rerank_off?: LadderRow;
  tool_routing?: {
    all_tools: number;
    all_tokens: number;
    by_stage: Record<string, { tools: number; tokens: number; saving_vs_all: number }>;
  };
  strategy?: Record<string, LadderRow & { "pass@1": number | null; avg_steps: number; avg_tokens: number }>;
  notes?: string[];
};

export default function EvalPage() {
  const [data, setData] = useState<Payload | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");

  async function load() {
    try {
      setData(await jget<Payload>("/api/eval/latest"));
    } catch {
      setData({ available: false });
    }
  }

  useEffect(() => { load(); }, []);

  async function rerun() {
    setBusy(true);
    setMessage("");
    const previous = data?.generated_at ?? "";
    try {
      await jpost("/api/eval/run", { modes: ["retrieval", "tool", "strategy"] });
      setMessage("评测已启动，等待新报告生成…");
      for (let i = 0; i < 60; i += 1) {
        await new Promise((resolve) => setTimeout(resolve, 3000));
        const next = await jget<Payload>("/api/eval/latest");
        if (next.generated_at && next.generated_at !== previous) {
          setData(next);
          setMessage("评测完成");
          break;
        }
      }
    } catch (e) {
      setMessage(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const ladder = data?.retrieval_ladder ?? {};
  const names = Object.keys(ladder);
  const maxHit = Math.max(0.0001, ...names.map((n) => ladder[n]["hit@5"] ?? 0));

  return (
    <>
      <h1>评测看板</h1>
      <p className="hint">
        主指标是 Top-5 文件定位命中率（先行指标），pass@1 是滞后指标。每一级只加一路召回。
      </p>

      <div className="row" style={{ marginBottom: 16 }}>
        <button className="primary" onClick={rerun} disabled={busy}>
          {busy ? "启动中…" : "重跑全部消融"}
        </button>
        <span className="mono" style={{ alignSelf: "center" }}>
          {data?.generated_at ? `上次生成 ${data.generated_at}` : "尚未生成"}
          {data?.cases != null ? ` · ${data.cases} 条用例` : ""}
          {message ? ` · ${message}` : ""}
        </span>
      </div>

      {!data?.available && names.length === 0 && (
        <div className="card">
          <p className="hint" style={{ margin: 0 }}>
            还没有评测结果。先运行：<code className="mono">python -m repopilot.cli make-demo</code>{" "}
            生成示例仓库与用例，再 <code className="mono">python -m repopilot.cli eval</code>。
          </p>
        </div>
      )}

      {names.length > 0 && (
        <>
          <h2>检索阶梯</h2>
          <div className="card">
            <table>
              <thead>
                <tr>
                  <th>配置</th>
                  <th style={{ width: "38%" }}>hit@5</th>
                  <th>hit@1</th>
                  <th>hit@3</th>
                  <th>MRR</th>
                </tr>
              </thead>
              <tbody>
                {names.map((n) => (
                  <tr key={n}>
                    <td className="mono">{n}</td>
                    <td>
                      <div className="bar">
                        <span style={{ width: `${(ladder[n]["hit@5"] / maxHit) * 100}%` }} />
                      </div>
                    </td>
                    <td>{ladder[n]["hit@1"].toFixed(3)}</td>
                    <td>{ladder[n]["hit@3"].toFixed(3)}</td>
                    <td>{ladder[n]["mrr"].toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {data?.rerank_off && (
              <p className="hint" style={{ marginTop: 10 }}>
                关闭重排：hit@5 = {data.rerank_off["hit@5"].toFixed(3)}，MRR ={" "}
                {data.rerank_off.mrr.toFixed(3)} —— 与最后一行的差值就是重排的净收益。
              </p>
            )}
          </div>
        </>
      )}

      {data?.tool_routing && (
        <>
          <h2>工具级路由的长上下文收益</h2>
          <div className="card">
            <p className="hint" style={{ marginTop: 0 }}>
              全量注入 {data.tool_routing.all_tools} 个工具 ≈{" "}
              {data.tool_routing.all_tokens} tokens/轮；按 stage 路由后：
            </p>
            <table>
              <thead>
                <tr>
                  <th>stage</th>
                  <th>工具数</th>
                  <th>schema tokens</th>
                  <th>节省</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.tool_routing.by_stage).map(([k, v]) => (
                  <tr key={k}>
                    <td className="mono">{k}</td>
                    <td>{v.tools}</td>
                    <td>{v.tokens}</td>
                    <td>{(v.saving_vs_all * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {data?.strategy && Object.keys(data.strategy).length > 0 && (
        <>
          <h2>三策略对比</h2>
          <div className="card">
            <table>
              <thead>
                <tr>
                  <th>策略</th>
                  <th>pass@1</th>
                  <th>平均步数</th>
                  <th>平均 tokens</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.strategy).map(([k, v]) => (
                  <tr key={k}>
                    <td className="mono">{k}</td>
                    <td>{v["pass@1"] == null ? "—" : v["pass@1"].toFixed(3)}</td>
                    <td>{v.avg_steps}</td>
                    <td>{v.avg_tokens}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {data?.notes?.length ? (
        <>
          <h2>备注</h2>
          <div className="card">
            <ul className="hint" style={{ margin: 0, paddingLeft: 18 }}>
              {data.notes.map((n, i) => <li key={i}>{n}</li>)}
            </ul>
          </div>
        </>
      ) : null}
    </>
  );
}
