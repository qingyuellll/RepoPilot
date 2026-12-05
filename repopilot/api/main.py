"""HTTP + SSE API。

为什么事件走 SSE 而不是 WebSocket / 轮询：
- 一次 run 的事件是**单向流**（stage/tool/verify/done），WebSocket 的双向能力用不上；
- 事件已经落库（events 表），SSE 只需要按 seq 增量读，天然支持断线重连（Last-Event-ID）。
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..agent.graph import AgentRunner
from ..config import Settings
from ..constants import RUN_WAITING, TERMINAL_STATUSES
from ..indexer.builder import IndexBuilder
from ..indexer.service import IndexService
from ..memory.mem0_lite import Mem0Lite
from ..memory.memorybank import MemoryBank
from ..tools.registry import describe_registry, tool_names
from ..trace import list_traces, read_trace


class RunRequest(BaseModel):
    issue: str
    test_cmd: str = "tests/"
    strategy: str = "rewoo_react_reflexion"
    routes: list[str] = ["symbol", "bm25", "vector", "graph"]
    repo: str | None = None


class EvalRequest(BaseModel):
    dataset: str | None = None
    modes: list[str] = ["retrieval", "strategy"]


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.load()
    app = FastAPI(title="RepoPilot API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
    )
    state: dict[str, object] = {}
    _runner_lock = threading.Lock()

    def runner() -> AgentRunner:
        # 双检锁：单例只建一次，避免并发请求各建一个 AgentRunner（各开一套 tracer/检索缓存）
        if "runner" not in state:
            with _runner_lock:
                if "runner" not in state:
                    state["runner"] = AgentRunner(s)
        return state["runner"]  # type: ignore[return-value]

    # ---------------- 基础 ----------------
    @app.get("/api/health")
    def health() -> dict:
        store = IndexBuilder(s).store
        return {
            "ok": True,
            "repo": str(s.repo_root),
            "index_version": store.get_meta("index_version"),
            "counts": store.stats(),
            "tools": tool_names(),
            "llm": getattr(runner().llm, "name", "scripted"),
            "sandbox": s.sandbox,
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
        rt = runner()
        run_id = f"run-{int(time.time() * 1000)}"

        def job() -> None:
            try:
                rt.run(req.issue, req.test_cmd, run_id=run_id, strategy=req.strategy,
                       routes=tuple(req.routes), repo=req.repo)
            except Exception as exc:  # noqa: BLE001
                rt.store.update_run(run_id, status="failed")
                rt.store.add_event(run_id, "error", {"message": f"{type(exc).__name__}: {exc}"})

        threading.Thread(target=job, daemon=True, name=f"run-{run_id}").start()
        return {"run_id": run_id, "status": "running"}

    @app.get("/api/runs")
    def list_runs(limit: int = 30) -> dict:
        rows = runner().store.list_runs(limit)
        return {"items": [dict(r) for r in rows]}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        row = runner().store.get_run(run_id)
        if not row:
            raise HTTPException(404, "run not found")
        data = dict(row)
        try:
            data["state"] = json.loads(data.get("state") or "{}")
        except json.JSONDecodeError:
            data["state"] = {}
        return data

    @app.post("/api/runs/{run_id}/approve")
    def approve(run_id: str) -> dict:
        rt = runner()
        row = rt.store.get_run(run_id)
        if not row:
            raise HTTPException(404, "run not found")
        threading.Thread(target=lambda: rt.resume(run_id), daemon=True).start()
        return {"run_id": run_id, "status": "resuming"}

    @app.get("/api/runs/{run_id}/events")
    async def events(request: Request, run_id: str, since: int = 0) -> StreamingResponse:
        store = runner().store
        if not store.get_run(run_id):
            raise HTTPException(404, "run not found")

        async def stream():
            last = since
            idle = 0
            while True:
                # 客户端已断开就退出，避免长任务留下无限 sleep 的僵尸协程
                if await request.is_disconnected():
                    return
                rows = store.events_since(run_id, last)
                for r in rows:
                    last = r["seq"]
                    payload = {"seq": r["seq"], "type": r["type"],
                               "ts": r["ts"], "payload": json.loads(r["payload"])}
                    yield f"id: {last}\nevent: {r['type']}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                row = store.get_run(run_id)
                if row and row["status"] in TERMINAL_STATUSES and not rows:
                    yield "event: end\ndata: {}\n\n"
                    return
                if not rows:
                    idle += 1
                    if idle % 20 == 0:
                        yield ": keep-alive\n\n"
                    await asyncio.sleep(0.5)
                else:
                    idle = 0

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ---------------- 观测 ----------------
    @app.get("/api/traces")
    def traces(limit: int = 30) -> dict:
        return {"items": list_traces(s.trace_dir, limit)}

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str) -> dict:
        path = s.trace_dir / f"{trace_id}.jsonl"
        if not path.exists():
            raise HTTPException(404, "trace not found")
        spans = read_trace(path)
        total = sum(x.get("duration_ms", 0) for x in spans)
        return {"trace_id": trace_id, "spans": spans, "total_ms": round(total, 1)}

    # ---------------- 记忆 ----------------
    @app.get("/api/memory")
    def memory() -> dict:
        rt = runner()
        bank = MemoryBank(rt.store, s.memorybank_half_life_h)
        facts = Mem0Lite(rt.store)
        return {
            "episodes": [dict(r) for r in rt.store.list_memories(limit=50)],
            "facts": [{"id": f.id, "subject": f.subject, "content": f.content} for f in facts.get_all(50)],
            "recall_demo": bank.render("测试 失败", k=3),
        }

    # ---------------- 评测 ----------------
    @app.get("/api/eval/latest")
    def eval_latest() -> dict:
        p = s.data_dir / "eval" / "latest.json"
        if not p.exists():
            return {"available": False}
        return json.loads(p.read_text(encoding="utf-8"))

    @app.post("/api/eval/run")
    def eval_run(req: EvalRequest) -> dict:
        from ..eval.ablations import run_all

        out = s.data_dir / "eval"
        out.mkdir(parents=True, exist_ok=True)

        def job() -> None:
            run_all(s, modes=req.modes, dataset=req.dataset)

        threading.Thread(target=job, daemon=True).start()
        return {"status": "started", "out_dir": str(out)}

    return app


def main() -> None:
    import uvicorn

    s = Settings.load()
    uvicorn.run(create_app(s), host="127.0.0.1", port=int(__import__("os").environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
