"""Prompt 集合。全部集中在这里，方便做 prompt 层面的消融（同一套模板只换开关）。

原则：每条指令都写成肯定句，直接说明要做什么；计划与诊断必须引用输入中的证据。
"""
from __future__ import annotations

PLAN_SYSTEM = (
    "你是仓库级代码维护 agent 的规划器。你的任务是给出最小改动计划："
    "改哪几个文件、每个文件改什么、怎么验证。优先用一处改动解决问题。"
    "计划里的每条事实都来自提供的代码上下文；上下文里缺少的事实，写成需要读取验证的项。"
)

ACT_SYSTEM = (
    "你是仓库级代码维护 agent 的执行器。你有两种合法输出："
    "调用给定工具读取仓库，或者直接输出 unified diff 补丁。两种输出都用 JSON 提交。"
    "每轮只做一个最小动作。已经读到失败位置并且能确定改动时，直接输出补丁；"
    "证据不足时，调用一个读取工具补齐证据。"
    "补丁使用 unified diff 格式，包含 ---/+++/@@ 头，路径相对仓库根目录。"
    "补丁只修改实现源码，现有测试文件与测试基线由仓库提供。"
)

REFLECT_SYSTEM = (
    "你是复盘器。输入是测试日志、已执行的动作、工具观察结果和上一轮结论。"
    "你的任务是给出下一条可执行策略：哪条判断与日志或工具输出冲突，下一步读取哪个文件的哪一段。"
    "每条判断都引用日志或工具输出中的具体行作为证据。"
)

# 语言专项说明：编码子 agent 按目标文件的语言拿到对应约定，减少跨语言误改。
LANGUAGE_BRIEFS: dict[str, str] = {
    "python": (
        "目标语言 Python（.py/.pyi）。保持模块点分导入；测试用 pytest，"
        "测试函数以 def test_ 开头；缩进与空行按原文；补丁路径相对仓库根。"
    ),
    "java": (
        "目标语言 Java（.java）。保持 package 声明、import 列表与类名一致；"
        "方法与类声明成对修改；测试用 JUnit 的 @Test，构建用 Maven 或 Gradle；"
        "补丁上下文的缩进与原文逐字一致。"
    ),
    "c": (
        "目标语言 C（.c/.h）。保持函数返回类型、指针星号与宏定义；"
        "头文件补充 include guard；声明与定义同步修改；构建用 CMake 或 Make。"
    ),
    "go": (
        "目标语言 Go（.go）。保持包名与目录一致；错误用显式 if err != nil 处理；"
        "方法接收者类型与命名保持；测试文件以 _test.go 结尾，测试函数为 func TestXxx。"
    ),
}


def language_brief(lang: str) -> str:
    return LANGUAGE_BRIEFS.get(lang, "")


def language_briefs(langs: list[str] | None) -> str:
    """按顺序拼接多个语言的约定，重复语言只保留一次。"""
    seen: list[str] = []
    for lang in langs or []:
        brief = language_brief(lang)
        if brief and brief not in seen:
            seen.append(brief)
    return "\n".join(seen)


def system_prompt(base: str, lang: str = "") -> str:
    """角色 system prompt；给了语言时追加该语言的专项约定。"""
    brief = language_brief(lang)
    return f"{base}\n{brief}" if brief else base


def plan_prompt(issue: str, context: str, memory: str, files: list[str],
                language_groups: dict[str, list[str]] | None = None,
                language_notes: list[str] | None = None) -> str:
    groups = language_groups or {}
    group_text = ""
    if len(groups) > 1:
        group_text = ("## 语言分组（按语言交给不同编码 agent）\n"
                      + "\n".join(f"- {lang}: {', '.join(paths[:6])}"
                                  for lang, paths in groups.items()) + "\n\n")
    note_text = ""
    if language_notes:
        note_text = ("## 语言与测试\n"
                     + "\n".join(f"- {note}" for note in language_notes) + "\n\n")
    return (
        f"## 任务\n{issue[:1500]}\n\n"
        f"{memory}\n\n"
        f"## 候选文件（按融合分排序）\n" + "\n".join(f"- {f}" for f in files) + "\n\n"
        f"{group_text}"
        f"{note_text}"
        f"## 检索到的代码上下文\n{context}\n\n"
        "## 输出\n"
        '严格输出 JSON：{"root_cause": "一句话", "steps": [{"id": 1, "file": "...", '
        '"lang": "python|java|c|go", "intent": "改什么", "expect": "改完应观察到的现象"}]}，'
        "steps 最多 4 步；每步的 lang 与 file 的扩展名一致。"
    )


def act_prompt(issue: str, plan: dict, tools_desc: str, observations: list[str],
               notes: list[str], *, step_idx: int, step_count: int,
               no_patch_streak: int, focus_file: str, language: str = "") -> str:
    obs = "\n".join(f"- {o}" for o in observations[-6:]) or "(尚无)"
    nts = "\n".join(f"- {n}" for n in notes[-4:]) or "(无)"
    parts = [
        f"## 任务\n{issue[:2000]}",
        f"## 计划\n{plan}",
        f"## 进度\n第 {step_idx + 1} 步，计划共 {step_count} 步；"
        f"连续 {no_patch_streak} 轮没有提出写操作。",
        f"## 已观察到的结果\n{obs}",
        f"## 上次复盘的结论\n{nts}",
        f"## 可用工具\n{tools_desc}",
    ]
    brief = language_brief(language)
    if brief:
        parts.insert(3, f"## 语言约定\n{brief}")
    if no_patch_streak >= 1:
        parts.append(
            "## 收敛要求\n"
            f"本轮直接输出补丁，目标文件：{focus_file or '由计划决定'}。\n"
            "输出格式："
            '{"patch": "--- a/路径\\n+++ b/路径\\n@@ -旧起始,旧行数 +新起始,新行数 @@\\n'
            ' 上下文行\\n-旧行\\n+新行"}\n'
            "补丁里的上下文行、缩进、行号与上面读到的原文逐字一致。"
        )
    else:
        parts.append(
            "## 输出\n"
            '读取工具：{"tool": "工具名", "args": {...}}\n'
            '直接补丁：{"patch": "unified diff 文本"}\n'
            '写工具：{"tool": "apply_patch", "args": {"patch": "unified diff 文本"}}'
        )
    return "\n\n".join(parts)


def reflect_prompt(issue: str, test_log: str, plan: dict, *, actions: list[str],
                   observations: list[str], prev_notes: list[str],
                   apply_error: str, languages: list[str] | None = None) -> str:
    acts = "\n".join(f"- {a}" for a in actions[-8:]) or "(无)"
    obs = "\n".join(f"- {o}" for o in observations[-6:]) or "(无)"
    prev = "\n".join(f"- {n}" for n in prev_notes[-4:]) or "(无)"
    briefs = language_briefs(languages)
    lang_text = f"## 语言约定\n{briefs}\n\n" if briefs else ""
    return (
        f"## 任务\n{issue[:1000]}\n\n"
        f"## 计划\n{plan}\n\n"
        f"{lang_text}"
        f"## 已执行的动作\n{acts}\n\n"
        f"## 工具观察结果\n{obs}\n\n"
        f"## 上一轮结论\n{prev}\n\n"
        f"## 补丁应用错误\n{apply_error or '(无)'}\n\n"
        f"## 测试日志\n{test_log[:6000]}\n\n"
        "## 输出\n"
        '严格输出 JSON：{"diagnosis": "与日志冲突的判断及证据", '
        '"next_check": "下一步读取哪个文件的哪一段", "patch_hint": "补丁方向"}'
    )
