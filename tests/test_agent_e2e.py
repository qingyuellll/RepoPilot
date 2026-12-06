"""端到端冒烟：LangGraph 六节点跑通、事件落库、trace 可回放、沙箱隔离。

不依赖 LLM（ScriptedLLM 降级）：验证的是**链路**，不是模型能力。
pass@1 相关断言只在有真实模型时才有意义，所以这里只断言结构与状态。
"""
from __future__ import annotations

import json

from repopilot.agent.graph import AgentRunner
from repopilot.agent.llm import ScriptedLLM
from repopilot.trace import read_trace

ISSUE = "test_discount_100_at_20 失败：apply_discount(100, 20) 返回 1980.0，期望 80.0"

# 演示仓库真实的修复：rate 是百分数，需要先除以 RATE_SCALE。
CALC_FIX = (
    "--- a/pkg/calc.py\n"
    "+++ b/pkg/calc.py\n"
    "@@ -6,4 +6,4 @@\n"
    " def apply_discount(price: float, rate: float) -> float:\n"
    '     """按百分比打折。rate=20 表示减价 20%。"""\n'
    "-    return price - price * rate\n"
    "+    return price - price * rate / RATE_SCALE\n"
    " \n"
)


def _patch_llm() -> ScriptedLLM:
    """先读目标文件，再按 act 提示里的"## 进度"返回能通过测试的补丁。"""
    llm = ScriptedLLM({
        "## 已观察到的结果\n(尚无)": json.dumps(
            {"tool": "read_range", "args": {"path": "pkg/calc.py", "start": 1, "end": 16}}),
        "## 进度": json.dumps({"patch": CALC_FIX}),
    })
    llm.produces_patches = True
    return llm


def test_runner_end_to_end(built_index):
    runner = AgentRunner(built_index, llm=_patch_llm())
    run_id, final = runner.run(ISSUE, "tests/test_calc.py", run_id="testrun01")

    assert final["stage"] == "finalize"
    assert final["status"] in ("no_change", "failed", "ok", "unavailable_llm")
    assert final["steps"] >= 2
    assert [c["file"] for c in final["candidates"]][0] != "tests/test_calc.py"

    # 事件落库（SSE 的数据源）
    events = runner.store.events_since(run_id, 0)
    types = {e["type"] for e in events}
    assert "stage" in types and "candidate" in types and "verify" in types

    # trace 可回放
    row = runner.store.get_run(run_id)
    spans = read_trace(built_index.trace_dir / f"{row['trace_id']}.jsonl")
    names = {s["name"] for s in spans}
    assert {"agent.run", "agent.locate", "agent.plan", "agent.act", "agent.verify"} <= names
    assert all("duration_ms" in s for s in spans)


def test_worktree_isolation(built_index):
    """Agent 只能在 worktree 里改，仓库工作区必须保持干净。"""
    runner = AgentRunner(built_index, llm=_patch_llm())
    before = (built_index.repo_root / "pkg" / "calc.py").read_text(encoding="utf-8")
    runner.run(ISSUE, "tests/test_calc.py", run_id="testrun02")
    after = (built_index.repo_root / "pkg" / "calc.py").read_text(encoding="utf-8")
    assert before == after, "沙箱必须隔离：不能改动用户工作区"


def test_sandbox_diff_is_valid_patch(built_index):
    from repopilot.sandbox.base import get_sandbox

    s = built_index
    sb = get_sandbox(s, "testrun03")
    sb.setup()
    target = sb.worktree / "pkg" / "calc.py"
    text = target.read_text(encoding="utf-8")
    target.write_text(text.replace("price - price * rate", "price - price * rate / RATE_SCALE"),
                      encoding="utf-8")
    diff = sb.diff()
    assert "RATE_SCALE" in diff and diff.startswith("diff --git"), diff[:200]
    sb.reset()
    assert sb.diff() == "", "reset 后必须完全回到基线"
    sb.cleanup()


def test_reflexion_notes_from_failure_log(built_index):
    runner = AgentRunner(built_index, llm=ScriptedLLM())
    _, final = runner.run(ISSUE, "tests/test_calc.py", run_id="testrun04")
    assert final.get("retries", 0) >= 1, "测试失败应触发 Reflexion"
    joined = " ".join(final.get("notes", []))
    assert ("assert" in joined) or ("失败信号" in joined), joined


def test_checkpoint_enables_resume(built_index):
    """中断恢复：interrupt_before=act 时状态应停在 act 前，且恢复后能跑到 finalize。"""
    s = built_index
    s.require_approval = True
    try:
        runner = AgentRunner(s, llm=_patch_llm())
        run_id, final = runner.run(ISSUE, "tests/test_calc.py", run_id="testrun05")
        row = runner.store.get_run(run_id)
        assert row["status"] == "waiting_approval", row["status"]
        _, resumed = runner.resume(run_id)
        assert resumed["stage"] == "finalize"
    finally:
        s.require_approval = False
