"""评测执行器：数据集 → 指标。

数据格式（一行一个 case，jsonl）：
{"id": "case-1", "issue": "...", "test_cmd": "tests/", "gold_files": ["pkg/a.py"], "gold_patch": ""}

`gold_files` 的来源建议：从**已合并 PR 的改动文件**反推。这样金标是"人真的改过哪"，
不是"模型觉得该改哪"，指标才有意义。`gold_patch` 仅在需要算 patch 相似度时才用。
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

from ..config import Settings
from ..indexer.builder import IndexBuilder
from ..indexer.store import Store
from ..logging import get_logger
from ..retriever.api import Retriever
from .metrics import CaseResult, aggregate

log = get_logger("repopilot.eval")


def load_dataset(path: Path | str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    cases = []
    for no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            log.warning("数据集第 %s 行不是合法 JSON，已跳过：%s", no, exc)
            continue
        if isinstance(row, dict) and str(row.get("issue", "")).strip():
            cases.append(row)
        else:
            log.warning("数据集第 %s 行缺少 issue 字段，已跳过", no)
    return cases


def eval_retrieval(settings: Settings, cases: list[dict],
                   routes: tuple[str, ...] = ("symbol", "bm25", "vector", "graph"),
                   rerank: bool = True, k: int = 8, tracer=None) -> dict:
    """只跑定位链路：不需要 LLM、不需要沙箱，秒级出结果。这是主指标。"""
    store = Store(settings.db_path)
    try:
        IndexBuilder(settings, store).ensure_index()
        rt = Retriever(settings, store, tracer=tracer)
        results: list[CaseResult] = []
        for case in cases:
            t0 = time.time()
            hits = rt.locate(case["issue"], top_files=k, routes=routes, rerank=rerank)
            results.append(CaseResult(
                case_id=case.get("id", "?"),
                predicted=[h.file for h in hits],
                gold=case.get("gold_files", []),
                tokens=sum(int(h.tokens) for h in hits),
                duration_ms=(time.time() - t0) * 1000,
                detail={"routes": list(routes), "rerank": rerank},
            ))
        return aggregate(results)
    finally:
        store.close()


def eval_strategy(settings: Settings, cases: list[dict], strategy: str,
                  limit: int | None = None) -> dict:
    """端到端：跑真实 agent + 沙箱测试。需要 LLM 才有意义，慢且贵，所以支持 limit。"""
    from ..agent.graph import AgentRunner

    # 消融只比较单 agent 策略：人工审批与团队模式固定关闭，结果按 status=ok 判定通过。
    eval_settings = dataclasses.replace(settings, require_approval=False, team_mode=False)
    runner = AgentRunner(eval_settings)
    results: list[CaseResult] = []
    selected = cases[: max(1, limit)] if limit else cases
    for case in selected:
        t0 = time.time()
        try:
            _, final = runner.run(case["issue"], case.get("test_cmd", "tests/"),
                                  strategy=strategy)
            passed = final.get("status") == "ok"
            pred = [c["file"] for c in final.get("candidates", [])]
        except Exception as exc:  # noqa: BLE001
            passed, pred = False, []
            final = {"error": f"{type(exc).__name__}: {exc}"}
        results.append(CaseResult(
            case_id=case.get("id", "?"), predicted=pred, gold=case.get("gold_files", []),
            passed=passed, tokens=int(final.get("tokens", 0)),
            steps=int(final.get("steps", 0)), duration_ms=(time.time() - t0) * 1000,
        ))
    out = aggregate(results)
    out["strategy"] = strategy
    return out


def eval_tool_routing(settings: Settings) -> dict:
    """量化"工具很多"的真实成本：全量注入 vs 按 stage 路由。"""
    from ..textutil import est_tokens
    from ..tools.registry import TOOLS, schema_list, select_tools

    all_tools = list(TOOLS.values())
    all_cost = est_tokens(json.dumps(schema_list(all_tools), ensure_ascii=False))
    rows = {}
    for stage in ("locate", "plan", "act", "apply", "verify", "reflect"):
        picked = select_tools(stage)
        cost = est_tokens(json.dumps(schema_list(picked), ensure_ascii=False))
        rows[stage] = {"tools": len(picked), "tokens": cost,
                       "saving_vs_all": round(1 - cost / max(all_cost, 1), 3)}
    return {"all_tools": len(all_tools), "all_tokens": all_cost, "by_stage": rows}
