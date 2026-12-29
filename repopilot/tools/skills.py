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
    evs = ctx.retriever.search(query, k=6)
    parts: list[str] = [impl.render_search(query, evs)]
    # 同一批 Evidence 直接给出文件与符号，跳过从格式化文本反解析路径。
    symbols_by_file: dict[str, str] = {}
    for ev in evs:
        if ev.file and ev.symbol_id:
            symbols_by_file.setdefault(ev.file, ev.symbol_id)
    for file, symbol_id in list(symbols_by_file.items())[:2]:
        parts.append(f"\n[影响面] {file}\n{ctx.graph.ego_summary(symbol_id)}")
    if ctx.settings and ctx.sandbox is not None:
        parts.append("\n[SBFL]\n" + impl.sbfl_rank(ctx, ctx.state.get("test_target")))
    return "\n".join(parts)


def skill_reproduce_bug(ctx: ToolContext, target: str | None = None) -> str:
    """跑一次失败测试并把断言差异抽出来——Reflexion 的输入就靠它。"""
    out = impl.run_test(ctx, target)
    lines = [ln.strip() for ln in out.splitlines()
             if any(k in ln for k in ("assert", "Error", "FAILED", "E   "))][:8]
    return out + "\n\n[failure_signals]\n" + "\n".join(lines)


def skill_apply_patch(ctx: ToolContext, patch: str) -> str:
    """只负责落盘。验证由 verify 节点统一执行，避免写工具绕过审批或重复跑测试。"""
    return impl.apply_patch(ctx, patch)


SKILLS: list[Tool] = [
    Tool("skill_locate_issue", "组合技能：四路召回 + 图影响面 + SBFL 一次给出定位结论（替代 3~5 轮工具调用）",
         READ, ("locate", "plan"), {"query": "issue 文本或关键标识符"}, skill_locate_issue, max_chars=6000),
    Tool("skill_reproduce_bug", "组合技能：跑失败测试并抽取断言差异，作为 Reflexion 的硬信号",
         EXEC, ("locate", "act", "reflect"), {"target?": "pytest 目标"}, skill_reproduce_bug, max_chars=5000),
    Tool("skill_apply_patch", "技能：应用 unified diff（仅在审批通过后的 apply 节点执行）",
         WRITE, ("apply",), {"patch": "unified diff"},
         skill_apply_patch, max_chars=5000),
]


def register_skills() -> None:
    for s in SKILLS:
        TOOLS.setdefault(s.name, s)


register_skills()
