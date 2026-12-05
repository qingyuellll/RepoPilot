"""评测指标。全部是"可对齐"指标，不需要人工打分。

- 定位类：Top-k 文件命中率、MRR —— 只需要 gold_files（从已合并 PR 反推即可）
- 结果类：pass@1 —— 由沙箱测试的真实退出码决定，不看模型自述
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class CaseResult:
    case_id: str
    predicted: list[str] = field(default_factory=list)
    gold: list[str] = field(default_factory=list)
    passed: bool | None = None
    tokens: int = 0
    steps: int = 0
    duration_ms: float = 0.0
    detail: dict = field(default_factory=dict)


def hit_at_k(predicted: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return 0.0
    top = set(predicted[:k])
    return 1.0 if top & set(gold) else 0.0


def recall_at_k(predicted: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(predicted[:k]) & set(gold)) / len(set(gold))


def mrr(predicted: list[str], gold: list[str]) -> float:
    gs = set(gold)
    for i, p in enumerate(predicted, start=1):
        if p in gs:
            return 1.0 / i
    return 0.0


def aggregate(results: list[CaseResult]) -> dict:
    n = len(results) or 1
    ks = (1, 3, 5)
    out: dict = {"n": len(results)}
    for k in ks:
        out[f"hit@{k}"] = round(sum(hit_at_k(r.predicted, r.gold, k) for r in results) / n, 4)
        out[f"recall@{k}"] = round(sum(recall_at_k(r.predicted, r.gold, k) for r in results) / n, 4)
    out["mrr"] = round(sum(mrr(r.predicted, r.gold) for r in results) / n, 4)
    judged = [r for r in results if r.passed is not None]
    out["pass@1"] = round(sum(1 for r in judged if r.passed) / len(judged), 4) if judged else None
    out["judged"] = len(judged)
    out["avg_tokens"] = int(sum(r.tokens for r in results) / n)
    out["avg_steps"] = round(sum(r.steps for r in results) / n, 2)
    out["avg_ms"] = round(sum(r.duration_ms for r in results) / n, 1)
    return out
