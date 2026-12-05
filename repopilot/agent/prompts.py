"""Prompt 集合。全部集中在这里，方便做 prompt 层面的消融（同一套模板只换开关）。"""
from __future__ import annotations

PLAN_SYSTEM = (
    "你是仓库级代码维护 agent 的规划器。你的任务不是写代码，而是给出**最小改动计划**："
    "改哪几个文件、每个文件改什么、怎么验证。宁少勿多，能用一处改动解决就绝不改两处。"
)

ACT_SYSTEM = (
    "你是仓库级代码维护 agent 的执行器。你只能通过给定工具操作仓库，不能直接输出整文件内容。"
    "每次只做一步最小的动作，然后等待观察结果。"
)

REFLECT_SYSTEM = (
    "你是复盘器。输入是测试失败的日志，你要给出**一条**可执行的修正策略，"
    "指出上一次判断错在哪（定位错、理解错、还是补丁写错），并说明下一步该查什么。"
)


def plan_prompt(issue: str, context: str, memory: str, files: list[str]) -> str:
    return (
        f"## 任务\n{issue[:1500]}\n\n"
        f"{memory}\n\n"
        f"## 候选文件（按融合分排序）\n" + "\n".join(f"- {f}" for f in files) + "\n\n"
        f"## 检索到的代码上下文\n{context}\n\n"
        "## 输出\n"
        '严格输出 JSON：{"root_cause": "一句话", "steps": [{"id": 1, "file": "...", '
        '"intent": "改什么", "expect": "改完应观察到的现象"}]}，steps 最多 4 步。'
    )


def act_prompt(issue: str, plan: dict, tools_desc: str, observations: list[str], notes: list[str]) -> str:
    obs = "\n".join(f"- {o}" for o in observations[-6:]) or "(尚无)"
    nts = "\n".join(f"- {n}" for n in notes[-4:]) or "(无)"
    return (
        f"## 任务\n{issue[:1200]}\n\n"
        f"## 计划\n{plan}\n\n"
        f"## 已观察到的结果\n{obs}\n\n"
        f"## 上次复盘的结论\n{nts}\n\n"
        f"## 可用工具\n{tools_desc}\n\n"
        "## 输出\n"
        '选一个工具就输出 {"tool": "工具名", "args": {...}}；'
        '如果已经可以给出修复，输出 {"patch": "完整的 unified diff（含 ---/+++/@@）"}。'
    )


def reflect_prompt(issue: str, test_log: str, plan: dict) -> str:
    return (
        f"## 任务\n{issue[:800]}\n\n"
        f"## 原计划\n{plan}\n\n"
        f"## 测试失败日志\n{test_log[:4000]}\n\n"
        "## 输出\n"
        '严格输出 JSON：{"diagnosis": "上次错在哪", "next_check": "下一步查什么", '
        '"patch_hint": "补丁该怎么改（可为空）"}'
    )
