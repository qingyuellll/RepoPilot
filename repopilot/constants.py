"""跨模块常量：把散落的魔法字符串与校验规则收敛到一处，改一处即全局生效。"""
from __future__ import annotations

import re

# 图节点前缀：区分"文件节点"与"符号节点"
FILE_PREFIX = "file:"

# 工具输出的结果标记（registry 与调用方共用，避免拼错）
TOOL_ERROR = "[tool_error]"
APPLIED = "[applied]"
APPLY_FAILED = "[apply failed]"

# 运行终态（run.status 的合法取值）
RUN_QUEUED = "queued"
RUN_RUNNING = "running"
RUN_WAITING = "waiting_approval"
RUN_OK = "ok"
RUN_FAILED = "failed"
RUN_NO_CHANGE = "no_change"
RUN_GAVE_UP = "gave_up"
RUN_UNAVAILABLE_LLM = "unavailable_llm"

TERMINAL_STATUSES = frozenset({RUN_OK, RUN_FAILED, RUN_NO_CHANGE, RUN_GAVE_UP,
                               RUN_UNAVAILABLE_LLM})

# CLI 与 HTTP API 共用的入参白名单
STRATEGIES = frozenset({"react", "rewoo", "rewoo_react", "rewoo_react_reflexion"})
ROUTES = frozenset({"symbol", "bm25", "vector", "graph"})
EVAL_MODES = frozenset({"retrieval", "tool", "strategy"})

# 入参标识符格式
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
