"""消融实验：一条命令跑完全部对照组并出图。

四组对照（缺一不可，否则简历上任何一个数字都站不住）：
  A 检索阶梯：vector → +bm25 → +symbol → +graph（+ 重排开关）
  B 工具路由：全量 schema vs 按 stage 注入的 token 成本
  C 三策略：react / rewoo / rewoo_react / rewoo_react_reflexion
  D SBFL 开关（仅在端到端模式下，由 `--sbfl` 控制）
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from ..config import Settings
from ..trace import Tracer
from .report import write_report
from .runner import eval_retrieval, eval_strategy, eval_tool_routing, load_dataset

LADDERS: list[tuple[str, ...]] = [
    ("vector",),
    ("bm25", "vector"),
    ("symbol", "bm25", "vector"),
    ("symbol", "bm25", "vector", "graph"),
]
STRATEGIES = ["react", "rewoo", "rewoo_react", "rewoo_react_reflexion"]


def _default_dataset(s: Settings) -> Path:
    for cand in (s.repo_root / "eval_issues.jsonl", s.data_dir / "eval_issues.jsonl",
                 Path(__file__).parent / "datasets" / "sample_issues.jsonl"):
        if cand.exists():
            return cand
    return s.repo_root / "eval_issues.jsonl"


def run_all(settings: Settings, modes: list[str] | None = None, dataset: str | None = None,
            limit: int = 5) -> dict:
    modes = modes or ["retrieval", "tool", "strategy"]
    s = settings
    tracer = Tracer(s.trace_dir, otel_endpoint=s.otel_endpoint)
    ds = Path(dataset) if dataset else _default_dataset(s)
    cases = load_dataset(ds)
    out_dir = s.data_dir / "eval"
    payload: dict = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "dataset": str(ds),
        "cases": len(cases),
        "notes": [],
    }
    if not cases:
        payload["notes"].append(
            f"数据集为空（{ds}）。先跑 `python -m repopilot.cli make-demo` 生成示例仓库与用例。")

    if "retrieval" in modes and cases:
        ladder: dict[str, dict] = {}
        for routes in LADDERS:
            name = "+".join(routes)
            ladder[name] = eval_retrieval(s, cases, routes=routes, rerank=True, tracer=tracer)
            print(f"[eval] retrieval {name:<38} hit@5={ladder[name]['hit@5']:.3f} "
                  f"mrr={ladder[name]['mrr']:.3f}")
        payload["retrieval_ladder"] = ladder
        payload["rerank_off"] = eval_retrieval(s, cases, routes=LADDERS[-1], rerank=False,
                                               tracer=tracer)
        print(f"[eval] retrieval rerank=off                hit@5={payload['rerank_off']['hit@5']:.3f}")

    if "tool" in modes:
        payload["tool_routing"] = eval_tool_routing(s)
        print(f"[eval] tool routing all={payload['tool_routing']['all_tokens']} tokens")

    if "strategy" in modes and cases:
        strat: dict[str, dict] = {}
        for name in STRATEGIES:
            strat[name] = eval_strategy(s, cases, name, limit=limit)
            print(f"[eval] strategy {name:<24} pass@1={strat[name]['pass@1']}")
        payload["strategy"] = strat
        payload["notes"].append(
            "pass@1 依赖真实模型；无 API Key 时 agent 走 ScriptedLLM 降级，"
            "策略组对比仅验证链路可跑，不构成性能结论。")

    path = write_report(out_dir, payload)
    print(f"[eval] 报告: {path}")
    print(f"[eval] 数据: {out_dir / 'latest.json'}")
    return payload
