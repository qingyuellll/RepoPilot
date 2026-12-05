"""LangGraph 编排 + SqliteSaver checkpoint + 人工介入。

为什么要有 checkpoint：一次任务可能有 4~8 个节点、几十次工具调用，
中途崩掉/被人工打断时必须能从断点继续，而不是从头烧一遍 token。
`interrupt_before=["act"]` 是人工审批闸——写操作前停下来等人点头。
"""
from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from ..config import Settings
from ..indexer.builder import IndexBuilder
from ..indexer.graph import get_graph as get_code_graph
from ..indexer.store import Store
from ..logging import get_logger
from ..memory.mem0_lite import Mem0Lite
from ..memory.memorybank import MemoryBank
from ..retriever.api import Retriever
from ..sandbox.base import get_sandbox
from ..trace import Tracer
from .llm import get_llm
from .nodes import AgentRuntime
from .state import RepoState, initial_state

log = get_logger("repopilot.agent")


def make_checkpointer(db_path: Path):
    """优先 SqliteSaver（可持久化、可跨进程恢复），不可用时退到内存并记录原因。"""
    try:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        try:
            return SqliteSaver(conn)
        except TypeError:
            return SqliteSaver.from_conn_string(str(db_path))
    except Exception as exc:  # noqa: BLE001
        log.warning("SqliteSaver 不可用，回退到内存 checkpoint，断点将不持久化：%s", exc)
        try:
            from langgraph.checkpoint.memory import MemorySaver

            return MemorySaver()
        except Exception as exc2:  # noqa: BLE001
            log.warning("MemorySaver 也不可用，禁用 checkpoint：%s", exc2)
            return None


def build_graph(runtime: AgentRuntime, checkpointer=None, interrupt_before: list[str] | None = None):
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(RepoState)
    g.add_node("locate", runtime.locate)
    g.add_node("plan", runtime.plan)
    g.add_node("act", runtime.act)
    g.add_node("verify", runtime.verify)
    g.add_node("reflect", runtime.reflect)
    g.add_node("finalize", runtime.finalize)

    g.add_edge(START, "locate")
    g.add_edge("locate", "plan")
    g.add_edge("plan", "act")
    g.add_edge("act", "verify")
    g.add_conditional_edges("verify", runtime.route_after_verify,
                            {"reflect": "reflect", "finalize": "finalize"})
    g.add_edge("reflect", "act")
    g.add_edge("finalize", END)

    kwargs: dict[str, Any] = {}
    if checkpointer is not None:
        kwargs["checkpointer"] = checkpointer
    if interrupt_before:
        kwargs["interrupt_before"] = interrupt_before
    return g.compile(**kwargs)


class AgentRunner:
    """一次 run 的完整装配：索引 → 运行时 → 图 → 执行/恢复。"""

    _locks: dict[str, threading.Lock] = {}

    def __init__(self, settings: Settings | None = None, llm=None) -> None:
        self.s = settings or Settings.load()
        self.store = Store(self.s.db_path)
        self.tracer = Tracer(self.s.trace_dir)
        self.retriever = Retriever(self.s, self.store, tracer=self.tracer)
        self.code_graph = get_code_graph(self.store)
        self.memory = MemoryBank(self.store, self.s.memorybank_half_life_h)
        self.facts = Mem0Lite(self.store)
        self.llm = llm or get_llm(self.s)
        self._graphs: dict[str, Any] = {}

    # ---------------- 装配 ----------------
    def _make_runtime(self, run_id: str, on_event: Callable[[str, dict], None] | None = None) -> AgentRuntime:
        sandbox = get_sandbox(self.s, run_id)
        sandbox.setup()
        runtime = AgentRuntime(
            settings=self.s, store=self.store, retriever=self.retriever, llm=self.llm,
            graph=self.code_graph, sandbox=sandbox, memory=self.memory, facts=self.facts,
            tracer=self.tracer, runner=on_event,
        )
        return runtime

    def _graph_for(self, run_id: str, on_event, interrupt: bool = True) -> tuple[Any, AgentRuntime]:
        runtime = self._make_runtime(run_id, on_event)
        ckpt = make_checkpointer(self.s.db_path)
        gate = ["act"] if (interrupt and self.s.require_approval) else None
        return build_graph(runtime, ckpt, gate), runtime

    def _cleanup(self, runtime: AgentRuntime, run_id: str) -> None:
        """回收 worktree：保留 trace 与 events，只删文件副本。"""
        try:
            runtime.sandbox.cleanup()
        except Exception as exc:  # noqa: BLE001 - 清理失败不能掩盖主结果，但要留一条日志
            log.warning("清理 %s 的 worktree 失败：%s", run_id, exc)

    # ---------------- 执行 ----------------
    def run(self, issue: str, test_cmd: str = "tests/", run_id: str | None = None,
            strategy: str = "rewoo_react_reflexion",
            routes: tuple[str, ...] = ("symbol", "bm25", "vector", "graph"),
            repo: str | None = None) -> tuple[str, RepoState]:
        run_id = run_id or uuid.uuid4().hex[:12]
        trace_id = self.tracer.new_trace()
        self.store.create_run(run_id, repo or str(self.s.repo_root), issue, test_cmd)
        self.store.update_run(run_id, trace_id=trace_id, status="running")

        def on_event(type_: str, payload: dict) -> None:
            # 事件落库 → SSE 与回放都从这里读，前端不需要长轮询 state
            self.store.add_event(run_id, type_, payload)

        graph, runtime = self._graph_for(run_id, on_event)
        cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": 40}
        state = initial_state(run_id, repo or str(self.s.repo_root), issue, test_cmd, strategy, routes)

        waiting = False
        try:
            with self.tracer.span("agent.run", run_id=run_id, strategy=strategy,
                                  routes=list(routes), issue=issue[:120]) as sp:
                final = graph.invoke(state, cfg)
                snapshot = graph.get_state(cfg)
                waiting = bool(snapshot.next) if snapshot else False
                if waiting:
                    self.store.update_run(run_id, status="waiting_approval",
                                          state=json.dumps(self._safe(final), ensure_ascii=False))
                    self.store.add_event(run_id, "awaiting_approval", {"next": list(snapshot.next)})
                else:
                    self.store.update_run(run_id, status=final.get("status", "done"),
                                          patch=final.get("patch", "")[:20000],
                                          state=json.dumps(self._safe(final), ensure_ascii=False))
                sp.set(status=final.get("status"), steps=final.get("steps"),
                       tokens=final.get("tokens"), patch_bytes=len(final.get("patch", "")))
                return run_id, final
        finally:
            if not waiting:                     # 停在审批闸前要保留 worktree 供 resume 继续
                self._cleanup(runtime, run_id)

    def resume(self, run_id: str) -> tuple[str, RepoState]:
        """审批通过后从断点继续（checkpoint 恢复，不重跑前面的节点）。"""
        snap_state = self.store.get_run(run_id)
        if not snap_state:
            raise KeyError(f"run 不存在: {run_id}")

        def on_event(type_: str, payload: dict) -> None:
            self.store.add_event(run_id, type_, payload)

        # 审批只做一次：恢复时重建一个不带 interrupt 的图（checkpoint 按 thread_id 续上）
        graph, runtime = self._graph_for(run_id, on_event, interrupt=False)
        cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": 40}
        try:
            graph.update_state(cfg, {"approved": True, "status": "running"})
            self.store.update_run(run_id, status="running")
            final = graph.invoke(None, cfg)
            self.store.update_run(run_id, status=final.get("status", "done"),
                                  patch=final.get("patch", "")[:20000],
                                  state=json.dumps(self._safe(final), ensure_ascii=False))
            return run_id, final
        finally:
            self._cleanup(runtime, run_id)

    @staticmethod
    def _safe(state: dict) -> dict:
        out = {}
        for k, v in state.items():
            if k.startswith("_"):
                continue
            if isinstance(v, (str, int, float, bool, type(None))):
                out[k] = v[:2000] if isinstance(v, str) else v
            elif isinstance(v, (list, tuple, dict)):
                try:
                    out[k] = json.loads(json.dumps(v, default=str))[:20] if isinstance(v, list) else json.loads(json.dumps(v, default=str))
                except Exception:  # noqa: BLE001
                    out[k] = str(v)[:500]
        return out
