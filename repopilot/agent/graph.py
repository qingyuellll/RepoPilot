"""LangGraph 编排 + SqliteSaver checkpoint + 人工介入。

为什么要有 checkpoint：一次任务可能有 4~8 个节点、几十次工具调用，
中途崩掉/被人工打断时必须能从断点继续，而不是从头烧一遍 token。

审批闸的位置是 `apply` 而不是 `act`：`act` 只读探索并提出 pending_action，
真正写文件的是唯一的 `apply` 节点，人工点头必须发生在写盘之前。
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from ..config import Settings
from ..constants import (RUN_ID_RE, RUN_FAILED, RUN_RUNNING, RUN_WAITING,
                         TERMINAL_STATUSES)
from ..indexer.graph import get_graph as get_code_graph
from ..indexer.store import Store
from ..logging import get_logger
from ..memory.mem0_lite import Mem0Lite
from ..memory.memorybank import MemoryBank
from ..retriever.api import Retriever
from ..sandbox.base import cleanup_stale_worktrees, get_sandbox
from ..trace import Tracer
from .llm import get_llm
from .nodes import AgentRuntime
from .state import RepoState, initial_state

log = get_logger("repopilot.agent")


def make_checkpointer(db_path: Path):
    """建立持久化 checkpoint。缺少依赖时立即失败，并给出安装命令。

    旧实现在缺包时静默退回 MemorySaver：服务看起来正常，重启后断点全部丢失。
    这里把依赖问题暴露在启动阶段，调用方拿到可读的错误。
    """
    try:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:
        raise RuntimeError(
            "缺少依赖 langgraph-checkpoint-sqlite，断点恢复不可用；"
            "请运行 pip install 'langgraph-checkpoint-sqlite>=2.0'"
        ) from exc

    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("PRAGMA busy_timeout=30000")
    try:
        return SqliteSaver(conn)
    except Exception:
        conn.close()
        raise


def close_checkpointer(checkpointer) -> None:
    """每个 run 新建的连接在 run 结束后关闭，避免长跑服务句柄泄漏。"""
    conn = getattr(checkpointer, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception as exc:  # noqa: BLE001
            log.warning("关闭 checkpoint 连接失败：%s", exc)


def prune_patch_files(data_dir: Path, retention_days: int) -> int:
    """删除超过保留期的补丁文件，与 run 保留期保持一致。"""
    patch_dir = Path(data_dir) / "patches"
    if not patch_dir.is_dir():
        return 0
    cutoff = time.time() - max(1, retention_days) * 86_400
    removed = 0
    for path in patch_dir.glob("*.diff"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
                removed += 1
        except OSError as exc:
            log.warning("删除过期补丁失败 %s：%s", path, exc)
    return removed


def build_graph(runtime: AgentRuntime, checkpointer=None,
                interrupt_before: list[str] | None = None):
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(RepoState)
    g.add_node("locate", runtime.locate)
    g.add_node("plan", runtime.plan)
    g.add_node("act", runtime.act)
    g.add_node("apply", runtime.apply)
    g.add_node("verify", runtime.verify)
    g.add_node("reflect", runtime.reflect)
    g.add_node("finalize", runtime.finalize)

    g.add_edge(START, "locate")
    g.add_edge("locate", "plan")
    g.add_edge("plan", "act")
    g.add_conditional_edges("act", runtime.route_after_act,
                            {"apply": "apply", "reflect": "reflect", "finalize": "finalize"})
    g.add_conditional_edges("apply", runtime.route_after_apply,
                            {"verify": "verify", "reflect": "reflect", "finalize": "finalize"})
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
    _locks_guard = threading.Lock()

    def __init__(self, settings: Settings | None = None, llm=None) -> None:
        self.s = settings or Settings.load()
        self.store = Store(self.s.db_path)
        self.tracer = Tracer(self.s.trace_dir, otel_endpoint=self.s.otel_endpoint)
        self.retriever = Retriever(self.s, self.store, tracer=self.tracer)
        self.code_graph = get_code_graph(self.store, self.s)
        self.memory = MemoryBank(self.store, self.s.memorybank_half_life_h,
                                 max_items=self.s.memory_max_items)
        self.facts = Mem0Lite(self.store)
        self.llm = llm or get_llm(self.s)
        try:
            removed = cleanup_stale_worktrees(self.s)
            if removed:
                log.info("启动清理：移除 %s 个超过 24 小时的 worktree", removed)
        except Exception as exc:  # noqa: BLE001 - 清理失败不阻断服务启动
            log.warning("清理过期 worktree 失败：%s", exc)

    # ---------------- 并发保护 ----------------
    def _acquire(self, run_id: str) -> bool:
        with self._locks_guard:
            lock = self._locks.get(run_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[run_id] = lock
            return lock.acquire(blocking=False)

    def _release(self, run_id: str) -> None:
        with self._locks_guard:
            lock = self._locks.pop(run_id, None)
            if lock is not None and lock.locked():
                lock.release()

    # ---------------- 装配 ----------------
    def _make_runtime(self, run_id: str,
                      on_event: Callable[[str, dict], None] | None = None) -> AgentRuntime:
        sandbox = get_sandbox(self.s, run_id)
        sandbox.setup()
        return AgentRuntime(
            settings=self.s, store=self.store, retriever=self.retriever, llm=self.llm,
            graph=self.code_graph, sandbox=sandbox, memory=self.memory, facts=self.facts,
            tracer=self.tracer, runner=on_event,
        )

    def _graph_for(self, run_id: str, on_event,
                   interrupt: bool = True) -> tuple[Any, AgentRuntime, Any]:
        runtime = None
        ckpt = None
        try:
            runtime = self._make_runtime(run_id, on_event)
            ckpt = make_checkpointer(self.s.db_path)
            if self.s.team_mode:
                from .team import TeamAgent

                gate = ["apply"] if (interrupt and self.s.require_approval) else None
                return TeamAgent(runtime).build(ckpt, gate), runtime, ckpt
            gate = ["apply"] if (interrupt and self.s.require_approval) else None
            return build_graph(runtime, ckpt, gate), runtime, ckpt
        except Exception:
            if ckpt is not None:
                close_checkpointer(ckpt)
            if runtime is not None:
                try:
                    runtime.sandbox.cleanup()
                except Exception:  # noqa: BLE001
                    pass
            raise

    def _cleanup(self, runtime: AgentRuntime, run_id: str) -> None:
        """回收 worktree：保留 trace 与 events，只删文件副本。"""
        try:
            runtime.sandbox.cleanup()
        except Exception as exc:  # noqa: BLE001 - 清理失败不能掩盖主结果，但要留一条日志
            log.warning("清理 %s 的 worktree 失败：%s", run_id, exc)

    def _persist(self, run_id: str, final: dict, status: str, error: str = "") -> None:
        patch = final.get("patch", "") or ""
        if patch:
            # 完整补丁落库，并另存一份文件方便直接 git apply；DB 不再只留前 20000 字符。
            patch_dir = self.s.data_dir / "patches"
            try:
                patch_dir.mkdir(parents=True, exist_ok=True)
                (patch_dir / f"{run_id}.diff").write_text(patch, encoding="utf-8")
            except OSError as exc:
                log.warning("补丁文件写入失败 run=%s: %s", run_id, exc)
        self.store.update_run(
            run_id, status=status, patch=patch,
            state=json.dumps(self._safe(final), ensure_ascii=False))
        if error:
            self.store.add_event(run_id, "error", {"message": error[:1000]})

    # ---------------- 执行 ----------------
    def run(self, issue: str, test_cmd: str = "", run_id: str | None = None,
            strategy: str = "rewoo_react_reflexion",
            routes: tuple[str, ...] = ("symbol", "bm25", "vector", "graph"),
            repo: str | None = None) -> tuple[str, RepoState]:
        run_id = run_id or uuid.uuid4().hex
        if not RUN_ID_RE.match(run_id):
            raise ValueError("run_id 只允许 8~64 位字母、数字、下划线与连字符")
        repo_path = repo or str(self.s.repo_root)
        if not self._acquire(run_id):
            raise RuntimeError(f"run 正在执行: {run_id}")
        if not self.store.create_run(run_id, repo_path, issue, test_cmd):
            self._release(run_id)
            raise ValueError(f"run 已存在: {run_id}")

        trace_id = self.tracer.new_trace()
        self.store.update_run(run_id, trace_id=trace_id, status=RUN_RUNNING)

        def on_event(type_: str, payload: dict) -> None:
            # 事件落库 → SSE 与回放都从这里读，前端不需要长轮询 state
            self.store.add_event(run_id, type_, payload)

        runtime = None
        checkpointer = None
        waiting = False
        state = initial_state(run_id, repo_path, issue, test_cmd, strategy, routes)
        try:
            graph, runtime, checkpointer = self._graph_for(run_id, on_event)
            cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": 40}
            with self.tracer.span("agent.run", run_id=run_id, strategy=strategy,
                                  routes=list(routes), issue=issue[:120]) as sp:
                final = graph.invoke(state, cfg)
                snapshot = graph.get_state(cfg)
                waiting = bool(snapshot.next) if snapshot else False
                if waiting:
                    self.store.update_run(
                        run_id, status=RUN_WAITING,
                        state=json.dumps(self._safe(final), ensure_ascii=False))
                    self.store.add_event(run_id, "awaiting_approval", {"next": list(snapshot.next)})
                else:
                    self._persist(run_id, final, final.get("status") or RUN_FAILED)
                sp.set(status=final.get("status"), steps=final.get("steps"),
                       tokens=final.get("tokens"), patch_bytes=len(final.get("patch", "")))
                return run_id, final
        except Exception as exc:  # noqa: BLE001 - 后台任务必须落成可读的失败，不留 running 僵尸
            log.exception("run %s 执行失败", run_id)
            failed = dict(state)
            failed.update(status=RUN_FAILED, error=f"{type(exc).__name__}: {exc}"[:1000])
            self._persist(run_id, failed, RUN_FAILED, error=str(exc))
            return run_id, failed
        finally:
            if checkpointer is not None:
                close_checkpointer(checkpointer)
            if runtime is not None and not waiting:
                self._cleanup(runtime, run_id)
            self._release(run_id)

    def resume(self, run_id: str, *, claimed: bool = False) -> tuple[str, RepoState]:
        """审批通过后从断点继续（checkpoint 恢复，不重跑前面的节点）。

        `claimed=True` 表示调用方已经原子地把状态从 waiting_approval 迁到 running
        （HTTP 审批接口使用）；默认路径在恢复前自行完成这次条件迁移。
        """
        if not RUN_ID_RE.match(run_id or ""):
            raise ValueError("run_id 非法")
        row = self.store.get_run(run_id)
        if not row:
            raise KeyError(f"run 不存在: {run_id}")
        status = row["status"]
        if status in TERMINAL_STATUSES:
            raise ValueError(f"run 已结束（{status}），不能恢复")
        if claimed:
            if status != RUN_RUNNING:
                raise ValueError(f"run 当前状态 {status} 不能按已批准恢复")
        elif status != RUN_WAITING:
            if status == RUN_RUNNING:
                raise RuntimeError(f"run 正在执行: {run_id}")
            raise ValueError(f"run 当前状态 {status} 不能恢复")
        if not self._acquire(run_id):
            raise RuntimeError(f"run 正在恢复: {run_id}")
        if not claimed and not self.store.transition_run(run_id, RUN_WAITING, RUN_RUNNING):
            self._release(run_id)
            fresh = self.store.get_run(run_id)
            now_status = fresh["status"] if fresh else ""
            if now_status in TERMINAL_STATUSES:
                raise ValueError(f"run 已结束（{now_status}），不能恢复")
            raise RuntimeError(f"run 正在恢复: {run_id}")

        trace_id = row["trace_id"] or ""
        if trace_id:
            self.tracer.use_trace(trace_id)
        else:
            trace_id = self.tracer.new_trace()
            self.store.update_run(run_id, trace_id=trace_id)

        def on_event(type_: str, payload: dict) -> None:
            self.store.add_event(run_id, type_, payload)

        runtime = None
        checkpointer = None
        waiting = False
        try:
            # 审批只做一次：恢复时重建一个不带 interrupt 的图（checkpoint 按 thread_id 续上）
            graph, runtime, checkpointer = self._graph_for(run_id, on_event, interrupt=False)
            cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": 40}
            graph.update_state(cfg, {"approved": True, "status": RUN_RUNNING})
            self.store.update_run(run_id, status=RUN_RUNNING)
            final = graph.invoke(None, cfg)
            snapshot = graph.get_state(cfg)
            waiting = bool(snapshot.next) if snapshot else False
            if waiting:
                self.store.update_run(
                    run_id, status=RUN_WAITING,
                    state=json.dumps(self._safe(final), ensure_ascii=False))
                self.store.add_event(run_id, "awaiting_approval", {"next": list(snapshot.next)})
            else:
                self._persist(run_id, final, final.get("status") or RUN_FAILED)
            return run_id, final
        except Exception as exc:  # noqa: BLE001
            log.exception("resume %s 失败", run_id)
            failed = {"run_id": run_id, "status": RUN_FAILED,
                      "error": f"{type(exc).__name__}: {exc}"[:1000]}
            self._persist(run_id, failed, RUN_FAILED, error=str(exc))
            return run_id, failed
        finally:
            if checkpointer is not None:
                close_checkpointer(checkpointer)
            if runtime is not None and not waiting:
                self._cleanup(runtime, run_id)
            self._release(run_id)

    @staticmethod
    def _safe(state: dict) -> dict:
        """落库前裁剪状态。patch 保持完整，其余字符串限长，列表限条数。"""
        out = {}
        for k, v in state.items():
            if k.startswith("_"):
                continue
            if k == "patch":
                out[k] = v if isinstance(v, str) else ""
            elif isinstance(v, (str, int, float, bool, type(None))):
                out[k] = v[:4000] if isinstance(v, str) else v
            elif isinstance(v, (list, tuple, dict)):
                try:
                    encoded = json.loads(json.dumps(v, default=str))
                    out[k] = encoded[:50] if isinstance(encoded, list) else encoded
                except Exception:  # noqa: BLE001
                    out[k] = str(v)[:500]
        return out
