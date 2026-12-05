"""Skills：把「多个 tool 的固定套路」封装成一次调用。

为什么要 skills 而不是继续加 tool：
- 每一次 tool 调用都是一次 LLM 往返，token 花在"决定下一步调哪个工具"上；
- 定位→复现→验证这三条链路步骤是固定的，让模型重复推理纯属浪费；
- skill 的 prompt 描述可以写成"意图级"，比 13 个原子工具的描述更省 token。

这也是"工具很多但不爆上下文"的关键：**原子工具负责表达力，skill 负责压缩调用轮数。**
"""
from __future__ import annotations

from .registry import EXEC, READ, WRITE, Tool, ToolContext, TOOLS
from . import impl


def skill_locate_issue(ctx: ToolContext, query: str) -> str:
    """一次拿到"该改哪 + 为什么 + 有多可信"：四路召回 + 图影响面 + SBFL。"""
    parts: list[str] = []
    parts.append(impl.search_repo(ctx, query))
    files = [ln.split()[0].split(":")[0] for ln in parts[0].splitlines()[1:4] if ln.strip()]
    for f in files[:2]:
        sym = ctx.store.chunks_by_file(f)
        if sym:
            sid = sym[0]["symbol_id"]
            parts.append(f"\n[影响面] {f}\n{ctx.graph.ego_summary(sid)}")
    if ctx.settings and ctx.sandbox is not None:
        parts.append("\n[SBFL]\n" + impl.sbfl_rank(ctx, ctx.state.get("test_target")))
    return "\n".join(parts)


def skill_reproduce_bug(ctx: ToolContext, target: str = "tests/") -> str:
    """跑一次失败测试并把断言差异抽出来——Reflexion 的输入就靠它。"""
    out = impl.run_test(ctx, target)
    lines = [ln.strip() for ln in out.splitlines()
             if any(k in ln for k in ("assert", "Error", "FAILED", "E   "))][:8]
    return out + "\n\n[failure_signals]\n" + "\n".join(lines)


def skill_apply_and_verify(ctx: ToolContext, patch: str, target: str = "tests/") -> str:
    """打补丁 + 立刻验证，一次调用替代"apply 再 run_test"两轮往返。"""
    applied = impl.apply_patch(ctx, patch)
    if not applied.startswith("[applied]"):
        return applied
    return applied + "\n\n" + impl.run_test(ctx, target)


SKILLS: list[Tool] = [
    Tool("skill_locate_issue", "组合技能：四路召回 + 图影响面 + SBFL 一次给出定位结论（替代 3~5 轮工具调用）",
         READ, ("locate", "plan"), {"query": "issue 文本或关键标识符"}, skill_locate_issue, max_chars=6000),
    Tool("skill_reproduce_bug", "组合技能：跑失败测试并抽取断言差异，作为 Reflexion 的硬信号",
         EXEC, ("locate", "act", "reflect"), {"target?": "pytest 目标"}, skill_reproduce_bug, max_chars=5000),
    Tool("skill_apply_and_verify", "组合技能：应用补丁后立即跑测试，省掉一轮工具往返",
         WRITE, ("act", "verify"), {"patch": "unified diff", "target?": "pytest 目标"},
         skill_apply_and_verify, max_chars=5000),
]


def register_skills() -> None:
    for s in SKILLS:
        TOOLS.setdefault(s.name, s)


register_skills()
