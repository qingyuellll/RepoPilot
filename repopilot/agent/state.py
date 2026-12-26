"""LangGraph 状态定义。

`RepoState` 是整条链路的中枢，字段一次设计到位——后期加字段会牵动所有节点。
最重要的一条：**state 里不存代码全文**，只存 chunk_id + 摘要，
全文靠 read_range 按需取（"状态外置"的最小实践，否则 checkpoint 会膨胀到几百 MB）。
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class RepoState(TypedDict, total=False):
    # 任务
    run_id: str
    repo: str
    issue: str
    test_cmd: str
    strategy: str            # react | rewoo | rewoo_react | rewoo_react_reflexion
    routes: tuple[str, ...]

    # 定位
    candidates: list[dict]   # FileHit.as_dict()
    evidence: list[dict]     # Evidence.as_dict()，只有 loc 与摘要
    sbfl: list[str]
    context_tokens: int
    languages: list[str]              # 本次涉及的语言，按候选文件出现顺序
    language_groups: dict[str, list[str]]   # 语言 -> 候选文件；团队模式据此分派子 agent
    language_notes: list[str]         # 每种语言的测试 runner 与构建系统摘要
    _context: str            # 打包好的上下文（节点间传递，不落库）
    _memory_block: str

    # 规划与执行
    plan: dict
    step_idx: int
    scratchpad: Annotated[list[str], operator.add]
    tool_calls: Annotated[list[dict], operator.add]

    # act 只提出动作，apply 是唯一落盘节点
    pending_action: dict
    pending_actions: list[dict]      # 团队模式按语言产出多个动作，apply 依次落盘
    pending_action_id: str
    pending_patch: str
    pending_files: list[str]
    apply_error: str
    no_patch_streak: int     # 连续多少轮 act 没有提出写操作
    give_up: str             # 停止重试的原因；空字符串表示继续

    # 验证
    patch: str
    test_plan: dict          # 基线阶段解析的测试命令，验证按它执行
    test_runs: Annotated[list[dict], operator.add]
    last_test_ok: bool | None

    # 反思
    notes: Annotated[list[str], operator.add]
    retries: int

    # 预算与状态机
    stage: str
    steps: int
    tokens: int
    started_at: float
    approved: bool
    status: str              # queued | running | waiting_approval | ok | failed | no_change | gave_up | unavailable_llm
    error: str
    memory_used: list[str]
    llm: str
    index_version: str

    # 多 Agent 团队协作
    role: str
    next: str                # Supervisor 的路由结果（供条件边读取）
    handoffs: Annotated[list[str], operator.add]


STAGE_ORDER = ("locate", "plan", "act", "apply", "verify", "reflect", "finalize")


def initial_state(run_id: str, repo: str, issue: str, test_cmd: str,
                  strategy: str = "rewoo_react_reflexion",
                  routes: tuple[str, ...] = ("symbol", "bm25", "vector", "graph")) -> RepoState:
    import time

    return RepoState(
        run_id=run_id, repo=repo, issue=issue, test_cmd=test_cmd,
        strategy=strategy, routes=routes,
        candidates=[], evidence=[], sbfl=[], context_tokens=0,
        languages=[], language_groups={}, language_notes=[],
        plan={}, step_idx=0, scratchpad=[], tool_calls=[],
        pending_action={}, pending_actions=[], pending_action_id="",
        pending_patch="", pending_files=[],
        apply_error="", no_patch_streak=0, give_up="",
        patch="", test_plan={}, test_runs=[], last_test_ok=None,
        notes=[], retries=0,
        stage="locate", steps=0, tokens=0, started_at=time.time(),
        approved=False, status="running", error="",
        memory_used=[], llm="", index_version="",
        role="supervisor", handoffs=[],
    )
