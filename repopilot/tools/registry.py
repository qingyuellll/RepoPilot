"""工具注册表 + 工具级路由。

两条设计（都来自竞品调研）：
1. **ACI 原则**（SWE-agent）：工具输出必须为 LLM 重写——带行号、限宽、限长、给"下一步"提示。
   直接吐 stdout 的工具，会让模型把 token 全花在解析噪声上。
2. **工具级路由**：按 stage 只注入子集。40 个工具全塞进 prompt，光 schema 就是 3~6k token，
   而且相似工具互相干扰会让选择准确率下降。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..constants import TOOL_ERROR
from ..logging import get_logger

READ, WRITE, EXEC = "read", "write", "exec"
log = get_logger("repopilot.tools.registry")

_INT_PARAMS = frozenset({"start", "end", "depth", "n", "timeout", "limit", "max_chars"})


@dataclass(slots=True)
class ToolContext:
    settings: Any
    store: Any
    graph: Any
    sandbox: Any
    retriever: Any
    memory: Any = None
    worktree: Path | None = None
    state: dict = field(default_factory=dict)
    emit: Any = None          # 可选回调 (type, payload)，工具内部发 warn/信息用
    run_id: str = ""


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    level: str
    stages: tuple[str, ...]
    params: dict[str, str]
    fn: Callable[..., str]
    max_chars: int = 4000

    def __call__(self, ctx: ToolContext, **kwargs: Any) -> str:
        try:
            raw = self.fn(ctx, **kwargs)
        except Exception as exc:  # noqa: BLE001 - 工具报错要回给模型，不能炸掉循环
            log.warning("工具 %s 执行失败 run=%s: %s: %s",
                        self.name, getattr(ctx, "run_id", ""), type(exc).__name__, exc)
            return f"{TOOL_ERROR} {self.name}: {type(exc).__name__}: {exc}"
        return aci_clip(raw, self.max_chars)

    @staticmethod
    def _param_type(name: str) -> str:
        return "integer" if name.rstrip("?") in _INT_PARAMS else "string"

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        k: {"type": self._param_type(k), "description": v}
                        for k, v in self.params.items()
                    },
                    "required": [k for k in self.params if not k.endswith("?")],
                },
            },
        }


def aci_clip(text: str, max_chars: int = 4000) -> str:
    """ACI 化：头尾各留一半，中间标注截断量，并给出"如何取更多"的提示。"""
    from ..textutil import clip

    text = text.replace("\r\n", "\n")
    if len(text) <= max_chars:
        return text
    marker = f"\n... [截断 {len(text) - max_chars} 字符] ...\n"
    body = clip(text, max_chars - 70, tail=True, marker=marker)
    return body + "\n[HINT] 用 read_range(path, start, end) 精确取局部，不要重读全文。"


def _build() -> dict[str, Tool]:
    from . import impl

    specs = [
        Tool("list_dir", "列目录（只给两层，标注文件大小与是否测试文件）", READ, ("locate", "act", "plan"),
             {"path?": "相对路径，默认 '.'"}, impl.list_dir),
        Tool("read_range", "读取文件指定行区间。只读区间，禁止整文件倾倒", READ, ("locate", "act", "plan", "reflect"),
             {"path": "相对仓库根的路径", "start": "起始行 1-based", "end": "结束行"}, impl.read_range),
        Tool("grep_symbol", "正则/关键词搜索，返回 file:line 摘要", READ, ("locate", "act", "plan"),
             {"pattern": "正则或关键词"}, impl.grep_symbol),
        Tool("find_references", "查某个符号的引用位置（来自符号图）", READ, ("act", "plan"),
             {"symbol": "符号短名或限定名"}, impl.find_references),
        Tool("get_call_graph", "取符号的 1~2 跳调用/被调用关系，用于判断影响面", READ, ("act", "plan"),
             {"symbol": "符号名", "depth?": "跳数，默认 1"}, impl.get_call_graph),
        Tool("search_repo", "混合检索（符号+BM25+向量+图），返回定义/引用与命中理由", READ,
             ("locate", "act", "plan"), {"query": "自然语言或标识符"}, impl.search_repo),
        Tool("get_diff", "查看当前 worktree 相对 HEAD 的改动", READ, ("act", "reflect", "verify"),
             {}, impl.get_diff),
        Tool("git_log", "查文件最近提交，寻找历史线索（谁改的、改了什么）", READ, ("locate", "act"),
             {"path?": "文件路径，留空看全局", "n?": "条数，默认 5"}, impl.git_log),
        Tool("sbfl_rank", "频谱故障定位：跑测试并给出最可疑的代码行（有失败测试时最准，当前支持 pytest）", EXEC,
             ("locate", "act", "reflect"), {"test_target?": "pytest 目标，默认自动"}, impl.sbfl_rank),
        Tool("apply_patch", "应用 unified diff 源码补丁（先 --check 再应用；测试文件由验证基线提供）", WRITE, ("apply",),
             {"patch": "unified diff 文本"}, impl.apply_patch),
        Tool("create_file", "新建源码文件（测试文件由验证基线提供）", WRITE, ("apply",),
             {"path": "路径", "content": "文件内容"}, impl.create_file),
        Tool("run_test", "在沙箱里跑测试，按构建文件自动选择 pytest/Maven/Gradle/go/CTest/Make", EXEC,
             ("verify", "reflect"), {"target?": "用例标识符、包/文件路径或完整命令，默认自动"},
             impl.run_test),
        Tool("run_lint", "跑编译/静态检查（Maven/Gradle/CMake/Make/go build，Python 用 ruff → compileall）",
             EXEC, ("verify", "reflect"), {}, impl.run_lint),
    ]
    return {t.name: t for t in specs}


TOOLS: dict[str, Tool] = _build()
try:                                    # skills = 组合多个 tool 的固定套路
    from . import skills as _skills     # noqa: F401  (import 时注册到 TOOLS)
except Exception as exc:                 # noqa: BLE001 - 技能缺失不阻断核心工具
    log.warning("skills 加载失败，仅提供基础工具: %s: %s", type(exc).__name__, exc)


def select_tools(stage: str, extra: list[str] | None = None) -> list[Tool]:
    """按 stage 路由工具子集。这是"长上下文优化"的第一层，不是可选项。"""
    picked = [t for t in TOOLS.values() if stage in t.stages]
    for name in extra or []:
        if name in TOOLS and TOOLS[name] not in picked:
            picked.append(TOOLS[name])
    return picked


def schema_list(tools: list[Tool]) -> list[dict]:
    return [t.schema() for t in tools]


def tool_names() -> list[str]:
    return list(TOOLS)


def describe_registry() -> str:
    rows = [f"{t.name:<16} {t.level:<6} stages={','.join(t.stages)}" for t in TOOLS.values()]
    return "\n".join(rows)
