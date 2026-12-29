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
import dataclasses
import hmac
import json
import re
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..agent.graph import AgentRunner, prune_patch_files
from ..config import Settings
from ..constants import (EVAL_MODES, ROUTES, RUN_ID_RE, RUN_QUEUED, RUN_RUNNING,
                         RUN_WAITING, STRATEGIES, TERMINAL_STATUSES, TRACE_ID_RE)
from ..indexer.builder import IndexBuilder
from ..indexer.service import IndexService
from ..indexer.store import Store
from ..logging import get_logger
from ..memory.mem0_lite import Mem0Lite
from ..memory.memorybank import MemoryBank
from ..sandbox.base import cleanup_stale_worktrees
from ..tools.registry import describe_registry, tool_names
from ..tools.testcmd import clean_target, looks_like_command
from ..trace import list_traces, prune_traces, read_trace

log = get_logger("repopilot.api")
WORKSPACE_ID_RE = re.compile(r"^[0-9a-f]{12}$")
MAX_ISSUE_CHARS = 20_000
MAX_UPLOAD_BYTES = 300 * 1024 * 1024
MAX_UPLOAD_FILES = 8_000
MAX_UPLOAD_FILE_BYTES = 50 * 1024 * 1024
UPLOAD_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".next", ".nuxt", ".tox",
    ".gradle", ".idea", ".vscode", "site-packages",
})
# 本地密钥文件不进入工作区：模型上下文与沙箱都不需要它们；.env.example 保留。
def _is_local_secret(name: str) -> bool:
    return name.startswith(".env") and not name.endswith(".example")


class RunRequest(BaseModel):
    issue: str
    test_cmd: str = ""
    strategy: str = "rewoo_react_reflexion"
    routes: list[str] = Field(default_factory=lambda: ["symbol", "bm25", "vector", "graph"])
    repo: str | None = None
    workspace: str = "default"


class EvalRequest(BaseModel):
    dataset: str | None = None
    modes: list[str] = Field(default_factory=lambda: ["retrieval", "tool", "strategy"])


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _upload_rel_parts(filename: str) -> list[str] | None:
    """把浏览器给的相对路径拆成安全组件；拒绝绝对路径与任何 `..` 段。"""
    raw = (filename or "").replace("\\", "/")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if parts and re.match(r"^[A-Za-z]:$", parts[0]):
        parts = parts[1:]
    if not parts or any(p == ".." for p in parts):
        return None
    return parts


def _git(cwd: Path, *args: str, timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.load()
    state: dict[str, object] = {}
    _runner_lock = threading.Lock()
    slots = threading.BoundedSemaphore(s.max_concurrent_runs)
    eval_lock = threading.Lock()
    ws_root = s.data_dir / "workspaces"
    workspaces: dict[str, dict] = {}
    _ws_lock = threading.Lock()

    def runner() -> AgentRunner:
        # 双检锁：单例只建一次，避免并发请求各建一个 AgentRunner（各开一套 tracer/检索缓存）
        if "runner" not in state:
            with _runner_lock:
                if "runner" not in state:
                    state["runner"] = AgentRunner(s)
        return state["runner"]  # type: ignore[return-value]

    # ---------------- 上传工作区 ----------------
    def _ws_meta_path(ws_id: str) -> Path:
        return ws_root / ws_id / "meta.json"

    def _load_ws_meta(ws_id: str) -> dict | None:
        if not WORKSPACE_ID_RE.match(ws_id or ""):
            return None
        path = _ws_meta_path(ws_id)
        if not path.is_file():
            return None
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        repo = Path(str(meta.get("repo", "")))
        data = Path(str(meta.get("data", "")))
        if not repo.is_dir() or not data.is_dir():
            return None
        if not (_under(repo, ws_root) and _under(data, ws_root)):
            return None
        meta["repo"] = str(repo.resolve())
        meta["data"] = str(data.resolve())
        return meta

    def _ws_settings(meta: dict) -> Settings:
        ws = dataclasses.replace(
            s,
            repo_root=Path(meta["repo"]),
            data_dir=Path(meta["data"]),
            git_root=None,
            repo_subdir=".",
            repo_python=None,
            test_command=None,
        )
        ws.ensure_dirs()
        return ws

    def workspace_entry(ws_id: str) -> dict:
        with _ws_lock:
            entry = workspaces.get(ws_id)
        if entry is not None:
            return entry
        meta = _load_ws_meta(ws_id)
        if meta is None:
            raise HTTPException(404, "workspace not found")
        ws_settings = _ws_settings(meta)
        entry = {"id": ws_id, "meta": meta, "settings": ws_settings,
                 "runner": AgentRunner(ws_settings)}
        with _ws_lock:
            return workspaces.setdefault(ws_id, entry)

    def select_runner(workspace: str) -> tuple[AgentRunner, Settings]:
        if workspace in ("", "default"):
            return runner(), s
        entry = workspace_entry(workspace)
        return entry["runner"], entry["settings"]

    def workspace_items() -> list[dict]:
        items = [{
            "id": "default", "name": "默认仓库", "repo": str(s.repo_root),
            "created": None, "file_count": None, "bytes": None,
            "index_version": runner().store.get_meta("index_version"),
        }]
        if not ws_root.is_dir():
            return items
        for child in sorted(ws_root.iterdir(), key=lambda p: p.name):
            meta = _load_ws_meta(child.name)
            if meta is None:
                continue
            items.append({
                "id": meta["id"], "name": meta.get("name") or meta["id"],
                "repo": meta["repo"], "created": meta.get("created"),
                "file_count": meta.get("file_count"), "bytes": meta.get("bytes"),
                "index_version": _stored_index_version(Path(meta["data"])),
            })
        return items

    def _stored_index_version(data_dir: Path | None = None) -> str | None:
        db = (data_dir or s.data_dir) / "repopilot.db"
        if not db.is_file():
            return None
        store = Store(db)
        try:
            return store.get_meta("index_version")
        finally:
            store.close()

    def _workspace_for_repo(repo: str) -> str:
        try:
            resolved = Path(repo).resolve()
        except OSError:
            return "default"
        if resolved == s.repo_root.resolve():
            return "default"
        if ws_root.is_dir():
            for child in sorted(ws_root.iterdir(), key=lambda p: p.name):
                meta = _load_ws_meta(child.name)
                if meta and Path(meta["repo"]).resolve() == resolved:
                    return meta["id"]
        return "default"

    def owner_of(run_id: str) -> tuple[AgentRunner, dict]:
        rt = runner()
        row = rt.store.get_run(run_id)
        if row:
            return rt, row
        if ws_root.is_dir():
            for child in sorted(ws_root.iterdir(), key=lambda p: p.name):
                meta = _load_ws_meta(child.name)
                if meta is None:
                    continue
                # 直接读库判断归属，只为命中的工作区装配 AgentRunner。
                probe = Store(Path(meta["data"]) / "repopilot.db")
                try:
                    found = probe.get_run(run_id)
                finally:
                    probe.close()
                if found:
                    entry = workspace_entry(meta["id"])
                    return entry["runner"], entry["runner"].store.get_run(run_id) or found
        raise HTTPException(404, "run not found")

    try:
        ws_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.warning("无法创建上传目录 %s：%s", ws_root, exc)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 启动时做一次保留期清理：终态 run 按天数和条数上限回收，进行中的永远保留
        try:
            removed = await asyncio.to_thread(
                runner().store.prune, s.retention_days, s.max_run_limit)
            traces = await asyncio.to_thread(
                prune_traces, s.trace_dir, s.retention_days)
            patches = await asyncio.to_thread(
                prune_patch_files, s.data_dir, s.retention_days)
            worktrees = await asyncio.to_thread(cleanup_stale_worktrees, s)
            if removed or traces or patches or worktrees:
                log.info("启动清理：删除 %s 条过期 run、%s 个旧 trace、%s 个旧补丁、%s 个过期 worktree",
                         removed, traces, patches, worktrees)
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

    def _spawn(job, name: str, run_id: str | None = None,
               rt: AgentRunner | None = None) -> None:
        if not slots.acquire(blocking=False):
            raise HTTPException(429, f"并发 run 已达上限（{s.max_concurrent_runs}）")

        def wrapped() -> None:
            try:
                job()
            except Exception as exc:  # noqa: BLE001 - 后台线程必须自己收尾
                log.exception("后台任务 %s 失败", name)
                if run_id:
                    try:
                        (rt or runner()).store.add_event(
                            run_id, "error", {"message": f"{type(exc).__name__}: {exc}"})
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
    def health(workspace: str = "default") -> dict:
        rt, ws = select_runner(workspace)
        return {
            "ok": True,
            "workspace": workspace,
            "repo": str(ws.repo_root),
            "index_version": rt.store.get_meta("index_version"),
            "counts": rt.store.stats(),
            "tools": tool_names(),
            "llm": getattr(rt.llm, "name", "scripted"),
            "sandbox": ws.sandbox,
            "auth": bool(s.api_token),
            "workspaces": workspace_items(),
        }

    # ---------------- 上传工作区 ----------------
    @app.get("/api/workspaces")
    def list_workspaces() -> dict:
        return {"items": workspace_items()}

    @app.post("/api/workspaces")
    def create_workspace(request: Request,
                         files: list[UploadFile] = File(...),
                         name: str = Form("")) -> dict:
        if not files:
            raise HTTPException(400, "没有收到文件")
        if len(files) > MAX_UPLOAD_FILES:
            raise HTTPException(400, f"文件数超过上限 {MAX_UPLOAD_FILES}")
        declared = request.headers.get("content-length") or ""
        if declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"上传体积超过上限 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB")

        incoming: list[tuple[UploadFile, list[str]]] = []
        for f in files:
            parts = _upload_rel_parts(f.filename or "")
            if parts:
                incoming.append((f, parts))
        if not incoming:
            raise HTTPException(400, "文件路径非法，未写入任何文件")

        firsts = {attrs[0] for _, attrs in incoming}
        strip_root = len(firsts) == 1 and all(len(attrs) >= 2 for _, attrs in incoming)

        ws_id = uuid.uuid4().hex[:12]
        ws_dir = ws_root / ws_id
        repo_dir = ws_dir / "repo"
        data_dir = ws_dir / "data"
        total = 0
        written = 0
        skipped = 0
        try:
            repo_dir.mkdir(parents=True, exist_ok=False)
            data_dir.mkdir(parents=True, exist_ok=True)
            for upload, attrs in incoming:
                rel = attrs[1:] if strip_root else attrs
                if not rel:
                    skipped += 1
                    continue
                if any(p in UPLOAD_SKIP_DIRS for p in rel[:-1]):
                    skipped += 1
                    continue
                if rel[-1] in (".DS_Store", "Thumbs.db") or _is_local_secret(rel[-1]):
                    skipped += 1
                    continue
                if getattr(upload, "size", None) and upload.size > MAX_UPLOAD_FILE_BYTES:
                    skipped += 1
                    continue
                dest = repo_dir.joinpath(*rel)
                if not _under(dest, repo_dir):
                    skipped += 1
                    continue
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("wb") as out:
                        while True:
                            chunk = upload.file.read(1024 * 1024)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > MAX_UPLOAD_BYTES:
                                raise HTTPException(
                                    413, f"上传体积超过上限 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB")
                            out.write(chunk)
                    written += 1
                except HTTPException:
                    raise
                except OSError:
                    skipped += 1
            if written == 0:
                raise HTTPException(400, "没有可写入的文件")

            for args, fail_msg in (
                (("init", "-q"), "初始化 git 仓库失败"),
                (("config", "user.email", "repopilot@localhost"), "配置 git 用户失败"),
                (("config", "user.name", "RepoPilot Upload"), "配置 git 用户失败"),
                (("config", "core.autocrlf", "false"), "配置 git 换行失败"),
                (("add", "-A", "-f"), "暂存上传文件失败"),
                (("commit", "-q", "-m", "upload: workspace snapshot"), "提交上传快照失败"),
            ):
                proc = _git(repo_dir, *args)
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout).strip()[:500]
                    raise HTTPException(400, f"{fail_msg}: {detail}")

            display = (name.strip()[:80] or
                       (incoming[0][1][0] if strip_root else "") or "上传仓库")
            meta = {
                "id": ws_id, "name": display, "repo": str(repo_dir.resolve()),
                "data": str(data_dir.resolve()), "created": time.time(),
                "file_count": written, "bytes": total, "skipped": skipped,
            }
            (ws_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            ws_settings = _ws_settings(meta)
            index_report: dict | None = None
            index_error = ""
            try:
                builder = IndexBuilder(ws_settings)
                try:
                    index_report = builder.full_rebuild().as_dict()
                finally:
                    builder.store.close()
            except Exception as exc:  # noqa: BLE001 - 文件已落盘，索引失败可重试
                index_error = f"{type(exc).__name__}: {exc}"
                log.exception("上传工作区 %s 建索引失败", ws_id)

            entry = {"id": ws_id, "meta": meta, "settings": ws_settings,
                     "runner": AgentRunner(ws_settings)}
            with _ws_lock:
                workspaces[ws_id] = entry
        except Exception:
            shutil.rmtree(ws_dir, ignore_errors=True)
            raise

        return {
            "workspace": meta, "index": index_report, "index_error": index_error,
            "items": workspace_items(),
        }

    # ---------------- 索引 ----------------
    @app.get("/api/index/status")
    def index_status(workspace: str = "default") -> dict:
        _, ws = select_runner(workspace)
        svc = IndexService(ws)
        try:
            return svc.status()
        finally:
            svc.close()

    @app.post("/api/index/rebuild")
    def index_rebuild(incremental: bool = True, workspace: str = "default") -> dict:
        _, ws = select_runner(workspace)
        b = IndexBuilder(ws)
        try:
            rep = b.incremental() if incremental else b.full_rebuild()
            return rep.as_dict()
        finally:
            b.store.close()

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
        rt, ws = select_runner(req.workspace)
        repo = str(ws.repo_root)
        if req.repo:
            candidate = Path(req.repo).expanduser()
            if not candidate.is_absolute():
                candidate = ws.repo_root / candidate
            if candidate.resolve() != ws.repo_root.resolve():
                raise HTTPException(400, "repo 必须是所选工作区的仓库根目录")
            repo = str(ws.repo_root.resolve())

        run_id = uuid.uuid4().hex

        def job() -> None:
            _, final = rt.run(issue, req.test_cmd, run_id=run_id, strategy=req.strategy,
                              routes=routes, repo=repo)
            row = rt.store.get_run(run_id)
            stored = row["status"] if row else None
            # 等待审批是 run 的正常半程状态：恢复接口会接着把它推到终态。
            if stored not in TERMINAL_STATUSES and stored != RUN_WAITING:
                log.warning("run %s 未落终态：%s（final=%s）",
                            run_id, stored, final.get("status") if final else None)

        _spawn(job, f"run-{run_id}", run_id=run_id, rt=rt)
        return {"run_id": run_id, "status": RUN_QUEUED}

    @app.get("/api/runs")
    def list_runs(limit: int = 30, workspace: str = "default") -> dict:
        rt, _ = select_runner(workspace)
        rows = rt.store.list_runs(max(1, min(limit, 200)))
        return {"items": [dict(r) for r in rows]}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        _validate_run_id(run_id)
        rt, row = owner_of(run_id)
        data = dict(row)
        try:
            data["state"] = json.loads(data.get("state") or "{}")
        except (json.JSONDecodeError, TypeError):
            data["state"] = {}
        data["workspace"] = _workspace_for_repo(str(data.get("repo") or ""))
        return data

    @app.post("/api/runs/{run_id}/approve")
    def approve(run_id: str) -> dict:
        _validate_run_id(run_id)
        rt, row = owner_of(run_id)
        if row["status"] != RUN_WAITING:
            raise HTTPException(409, f"当前状态 {row['status']} 不允许审批")
        if not rt.store.transition_run(run_id, RUN_WAITING, RUN_RUNNING):
            raise HTTPException(409, "run 状态已变化，无法审批")
        try:
            _spawn(lambda: rt.resume(run_id, claimed=True), f"resume-{run_id}",
                   run_id=run_id, rt=rt)
        except Exception:
            rt.store.transition_run(run_id, RUN_RUNNING, RUN_WAITING)
            raise
        return {"run_id": run_id, "status": RUN_RUNNING}

    @app.get("/api/runs/{run_id}/events")
    async def events(request: Request, run_id: str, since: int = 0) -> StreamingResponse:
        _validate_run_id(run_id)
        rt, _ = owner_of(run_id)
        store = rt.store

        async def stream():
            last = max(0, since)
            # EventSource 断线重连时自动带 Last-Event-ID；取两者较大值续传。
            resume_from = request.headers.get("last-event-id", "").strip()
            if resume_from.isdigit():
                last = max(last, int(resume_from))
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
        cap = max(1, min(limit, 200))
        dirs = [s.trace_dir]
        if ws_root.is_dir():
            for child in sorted(ws_root.iterdir(), key=lambda p: p.name):
                meta = _load_ws_meta(child.name)
                if meta:
                    dirs.append(Path(meta["data"]) / "traces")
        seen: dict[str, dict] = {}
        for d in dirs:
            for item in list_traces(d, cap):
                key = str(item.get("trace_id") or item.get("id") or "")
                seen.setdefault(key, item)
        return {"items": list(seen.values())[:cap]}

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str) -> dict:
        if not TRACE_ID_RE.match(trace_id):
            raise HTTPException(400, "trace_id 非法")
        dirs = [s.trace_dir]
        if ws_root.is_dir():
            for child in sorted(ws_root.iterdir(), key=lambda p: p.name):
                meta = _load_ws_meta(child.name)
                if meta:
                    dirs.append(Path(meta["data"]) / "traces")
        for d in dirs:
            path = d / f"{trace_id}.jsonl"
            if path.is_file():
                spans = read_trace(path)
                total = sum(x.get("duration_ms", 0) for x in spans)
                return {"trace_id": trace_id, "spans": spans,
                        "total_ms": round(total, 1)}
        raise HTTPException(404, "trace not found")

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
            "recall_demo": bank.render("测试 失败", k=3, reinforce=False),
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
