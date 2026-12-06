"""HTTP + SSE API。

为什么事件走 SSE 而不是 WebSocket / 轮询：
- 一次 run 的事件是**单向流**（stage/tool/verify/done），WebSocket 的双向能力用不上；
- 事件已经落库（events 表），SSE 只需要按 seq 增量读，天然支持断线重连（Last-Event-ID）。

安全边界：
1. 配置了 `REPOPILOT_API_TOKEN` 时，所有 `/api` 请求必须带 token（SSE 允许查询参数，因为
   EventSource 不能自定义请求头）。
2. CORS 默认只放行本机前端；通配符需要显式配置。
3. run_id 只接受服务端生成的 UUID；路径类参数（trace_id、dataset）全部做白名单校验。
4. 并发 run 有硬上限，超出返回 429，避免一个页面把 CPU/沙箱打满。
"""
from __future__ import annotations

import asyncio
import hmac
import json
import re
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from ..agent.graph import AgentRunner
from ..config import Settings
from ..constants import (RUN_QUEUED, RUN_RUNNING, RUN_WAITING,
                         TERMINAL_STATUSES)
from ..indexer.builder import IndexBuilder
from ..indexer.service import IndexService
from ..logging import get_logger
from ..memory.mem0_lite import Mem0Lite
from ..memory.memorybank import MemoryBank
from ..sandbox.base import cleanup_stale_worktrees
from ..tools.registry import describe_registry, tool_names
from ..tools.testcmd import clean_target, looks_like_command
from ..trace import list_traces, prune_traces, read_trace

log = get_logger("repopilot.api")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
STRATEGIES = frozenset({"react", "rewoo", "rewoo_react", "rewoo_react_reflexion"})
ROUTES = frozenset({"symbol", "bm25", "vector", "graph"})
EVAL_MODES = frozenset({"retrieval", "tool", "strategy"})
MAX_ISSUE_CHARS = 20_000


class RunRequest(BaseModel):
    issue: str
    test_cmd: str = ""
    strategy: str = "rewoo_react_reflexion"
    routes: list[str] = ["symbol", "bm25", "vector", "graph"]
    repo: str | None = None


class EvalRequest(BaseModel):
    dataset: str | None = None
    modes: list[str] = ["retrieval", "strategy"]


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.load()
    state: dict[str, object] = {}
    _runner_lock = threading.Lock()
    slots = threading.BoundedSemaphore(s.max_concurrent_runs)
    eval_lock = threading.Lock()

    def runner() -> AgentRunner:
        # 双检锁：单例只建一次，避免并发请求各建一个 AgentRunner（各开一套 tracer/检索缓存）
        if "runner" not in state:
            with _runner_lock:
                if "runner" not in state:
                    state["runner"] = AgentRunner(s)
        return state["runner"]  # type: ignore[return-value]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 启动时做一次保留期清理：终态 run 按天数和条数上限回收，进行中的永远保留
        try:
            removed = await asyncio.to_thread(
                runner().store.prune, s.retention_days, s.max_run_limit)
            traces = await asyncio.to_thread(
                prune_traces, s.trace_dir, s.retention_days)
            worktrees = await asyncio.to_thread(cleanup_stale_worktrees, s)
            if removed or traces or worktrees:
                log.info("启动清理：删除 %s 条过期 run、%s 个旧 trace、%s 个过期 worktree",
                         removed, traces, worktrees)
        except Exception as exc:  # noqa: BLE001 - 清理失败不阻断服务启动
            log.warning("启动清理失败：%s", exc)
        yield

    app = FastAPI(title="RepoPilot API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=list(s.cors_origins),
        allow_credentials=False, allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-RepoPilot-Token", "Authorization"],
    )

    def _token_matches(supplied: str, expected: str) -> bool:
        # compare_digest 对非 ASCII str 会抛 TypeError；统一按 UTF-8 字节比较。
        try:
            left = supplied.encode("utf-8")
            right = expected.encode("utf-8")
        except UnicodeEncodeError:
            return False
        return hmac.compare_digest(left, right)

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        if s.api_token and request.url.path.startswith("/api"):
            supplied = request.headers.get("x-repopilot-token") or ""
            auth = request.headers.get("authorization") or ""
            if auth.lower().startswith("bearer "):
                supplied = auth[7:].strip()
            if not supplied and request.url.path.endswith("/events"):
                # EventSource 不能设置请求头，查询参数只对 SSE 端点开放。
                supplied = request.query_params.get("token") or ""
            if not _token_matches(supplied, s.api_token):
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return await call_next(request)

    def _validate_run_id(run_id: str) -> str:
        if not RUN_ID_RE.match(run_id or ""):
            raise HTTPException(400, "run_id 非法")
        return run_id

    def _spawn(job, name: str, run_id: str | None = None) -> None:
        if not slots.acquire(blocking=False):
            raise HTTPException(429, f"并发 run 已达上限（{s.max_concurrent_runs}）")

        def wrapped() -> None:
            try:
                job()
            except Exception as exc:  # noqa: BLE001 - 后台线程必须自己收尾
                log.exception("后台任务 %s 失败", name)
                if run_id:
                    try:
                        runner().store.add_event(run_id, "error",
                                                 {"message": f"{type(exc).__name__}: {exc}"})
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                slots.release()

        try:
            threading.Thread(target=wrapped, daemon=True, name=name).start()
        except Exception:
            slots.release()
            raise

    # ---------------- 基础 ----------------
    @app.get("/api/health")
    def health() -> dict:
        store = runner().store
        return {
            "ok": True,
            "repo": str(s.repo_root),
            "index_version": store.get_meta("index_version"),
            "counts": store.stats(),
            "tools": tool_names(),
            "llm": getattr(runner().llm, "name", "scripted"),
            "sandbox": s.sandbox,
            "auth": bool(s.api_token),
        }

    # ---------------- 索引 ----------------
    @app.get("/api/index/status")
    def index_status() -> dict:
        return IndexService(s).status()

    @app.post("/api/index/rebuild")
    def index_rebuild(incremental: bool = True) -> dict:
        b = IndexBuilder(s)
        rep = b.incremental() if incremental else b.full_rebuild()
        return rep.as_dict()

    @app.get("/api/tools")
    def tools() -> dict:
        return {"registry": describe_registry(), "names": tool_names()}

    # ---------------- 运行 ----------------
    @app.post("/api/runs")
    def create_run(req: RunRequest) -> dict:
        issue = req.issue.strip()
        if not issue or len(issue) > MAX_ISSUE_CHARS:
            raise HTTPException(400, f"issue 长度必须在 1~{MAX_ISSUE_CHARS} 字符")
        if "\x00" in req.test_cmd or len(req.test_cmd) > 500:
            raise HTTPException(400, "test_cmd 非法")
        try:
            if not looks_like_command(req.test_cmd):
                clean_target(req.test_cmd)
        except ValueError as exc:
            raise HTTPException(400, f"test_cmd 非法: {exc}") from exc
        if req.strategy not in STRATEGIES:
            raise HTTPException(400, f"strategy 必须是 {sorted(STRATEGIES)} 之一")
        routes = tuple(dict.fromkeys(req.routes))
        if not routes or set(routes) - ROUTES:
            raise HTTPException(400, f"routes 只能包含 {sorted(ROUTES)}")
        repo = str(s.repo_root)
        if req.repo:
            candidate = Path(req.repo).expanduser()
            if not candidate.is_absolute():
                candidate = s.repo_root / candidate
            if candidate.resolve() != s.repo_root.resolve():
                raise HTTPException(400, "repo 必须是服务配置的仓库根目录")
            repo = str(s.repo_root.resolve())

        rt = runner()
        run_id = uuid.uuid4().hex

        def job() -> None:
            final = rt.run(issue, req.test_cmd, run_id=run_id, strategy=req.strategy,
                           routes=routes, repo=repo)
            status = final.get("status") if final else None
            if status not in TERMINAL_STATUSES:
                log.warning("run %s 未落终态：%s", run_id, status)

        _spawn(job, f"run-{run_id}", run_id=run_id)
        return {"run_id": run_id, "status": RUN_QUEUED}

    @app.get("/api/runs")
    def list_runs(limit: int = 30) -> dict:
        rows = runner().store.list_runs(max(1, min(limit, 200)))
        return {"items": [dict(r) for r in rows]}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        _validate_run_id(run_id)
        row = runner().store.get_run(run_id)
        if not row:
            raise HTTPException(404, "run not found")
        data = dict(row)
        try:
            data["state"] = json.loads(data.get("state") or "{}")
        except (json.JSONDecodeError, TypeError):
            data["state"] = {}
        return data

    @app.post("/api/runs/{run_id}/approve")
    def approve(run_id: str) -> dict:
        _validate_run_id(run_id)
        rt = runner()
        row = rt.store.get_run(run_id)
        if not row:
            raise HTTPException(404, "run not found")
        if row["status"] != RUN_WAITING:
            raise HTTPException(409, f"当前状态 {row['status']} 不允许审批")
        _spawn(lambda: rt.resume(run_id), f"resume-{run_id}", run_id=run_id)
        return {"run_id": run_id, "status": RUN_RUNNING}

    @app.get("/api/runs/{run_id}/events")
    async def events(request: Request, run_id: str, since: int = 0) -> StreamingResponse:
        _validate_run_id(run_id)
        store = runner().store
        if not await asyncio.to_thread(store.get_run, run_id):
            raise HTTPException(404, "run not found")

        async def stream():
            last = max(0, since)
            idle = 0
            while True:
                # 客户端已断开就退出，避免长任务留下无限 sleep 的僵尸协程
                if await request.is_disconnected():
                    return
                rows = await asyncio.to_thread(store.events_since, run_id, last)
                for r in rows:
                    last = r["seq"]
                    try:
                        payload_body = json.loads(r["payload"])
                    except (json.JSONDecodeError, TypeError):
                        payload_body = {"raw": str(r["payload"])[:1000]}
                    payload = {"seq": r["seq"], "type": r["type"],
                               "ts": r["ts"], "payload": payload_body}
                    yield (f"id: {last}\nevent: {r['type']}\n"
                           f"data: {json.dumps(payload, ensure_ascii=False)}\n\n")
                row = await asyncio.to_thread(store.get_run, run_id)
                if row and row["status"] in TERMINAL_STATUSES and not rows:
                    yield "event: end\ndata: {}\n\n"
                    return
                if not rows:
                    idle += 1
                    if idle % 15 == 0:
                        yield ": keep-alive\n\n"
                    await asyncio.sleep(1.0)
                else:
                    idle = 0

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    # ---------------- 观测 ----------------
    @app.get("/api/traces")
    def traces(limit: int = 30) -> dict:
        return {"items": list_traces(s.trace_dir, max(1, min(limit, 200)))}

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str) -> dict:
        if not TRACE_ID_RE.match(trace_id):
            raise HTTPException(400, "trace_id 非法")
        path = s.trace_dir / f"{trace_id}.jsonl"
        if not path.is_file():
            raise HTTPException(404, "trace not found")
        spans = read_trace(path)
        total = sum(x.get("duration_ms", 0) for x in spans)
        return {"trace_id": trace_id, "spans": spans, "total_ms": round(total, 1)}

    # ---------------- 记忆 ----------------
    @app.get("/api/memory")
    def memory() -> dict:
        rt = runner()
        bank = MemoryBank(rt.store, s.memorybank_half_life_h,
                          max_items=s.memory_max_items)
        facts = Mem0Lite(rt.store)
        return {
            "episodes": [dict(r) for r in rt.store.list_memories(limit=50)],
            "facts": [{"id": f.id, "subject": f.subject, "content": f.content}
                      for f in facts.get_all(50)],
            "recall_demo": bank.render("测试 失败", k=3),
        }

    # ---------------- 评测 ----------------
    @app.get("/api/eval/latest")
    def eval_latest() -> dict:
        p = s.data_dir / "eval" / "latest.json"
        if not p.is_file():
            return {"available": False}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("评测报告读取失败：%s", exc)
            return {"available": False, "error": "评测报告损坏，请重新运行"}

    @app.post("/api/eval/run")
    def eval_run(req: EvalRequest) -> dict:
        from ..eval.ablations import run_all

        modes = [m for m in req.modes if m]
        if not modes or set(modes) - EVAL_MODES:
            raise HTTPException(400, f"modes 只能包含 {sorted(EVAL_MODES)}")
        dataset: str | None = None
        if req.dataset:
            path = Path(req.dataset).expanduser()
            if not path.is_absolute():
                path = s.repo_root / path
            if not (_under(path, s.data_dir) or _under(path, s.repo_root)):
                raise HTTPException(400, "dataset 必须位于 data_dir 或仓库根目录内")
            dataset = str(path.resolve())
        if not eval_lock.acquire(blocking=False):
            raise HTTPException(409, "已有评测在运行")

        out = s.data_dir / "eval"

        def job() -> None:
            try:
                run_all(s, modes=modes, dataset=dataset)
            except Exception as exc:  # noqa: BLE001
                log.exception("评测失败")
                try:
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "error.json").write_text(
                        json.dumps({"error": f"{type(exc).__name__}: {exc}"},
                                   ensure_ascii=False), encoding="utf-8")
                except OSError:
                    pass
                raise
            finally:
                eval_lock.release()

        try:
            _spawn(job, "eval")
        except Exception:
            if eval_lock.locked():
                eval_lock.release()
            raise
        return {"status": "started", "out_dir": str(out)}

    return app


def main() -> None:
    import os

    import uvicorn

    s = Settings.load()
    uvicorn.run(create_app(s), host="127.0.0.1",
                port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
