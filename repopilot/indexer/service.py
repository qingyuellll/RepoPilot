"""索引服务：**独立进程**。

为什么必须独立：索引是 CPU/IO 密集、可离线批量、脏了可以重建；
Agent 进程是 IO 等待型、要求低延迟，不能因为一次全量重建卡住。
两者放一个进程里，一次大仓库重建就能让 API handler 超时。

职责：
1. 每 `watch_interval` 秒做一次增量（按 sha1 diff）；
2. 每 `full_rebuild_interval` 秒做一次全量重建（清掉增量累积的悬挂数据）；
3. 写心跳与最近报告，供 API/前端读取；
4. 操作系统文件锁防止起两个服务互相踩；进程崩溃时锁由内核释放。
"""
from __future__ import annotations

import argparse
import json
import time

from ..config import Settings
from ..locking import FileLock, LockBusy
from ..logging import get_logger
from ..trace import Tracer
from .builder import IndexBuilder, IndexReport

log = get_logger("repopilot.indexer.service")


class IndexService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or Settings.load()
        self.builder = IndexBuilder(self.s)
        self.tracer = Tracer(self.s.trace_dir, otel_endpoint=self.s.otel_endpoint)
        self._last_full = 0.0
        self._last_report: dict = {}

    # ---------------- 单步 ----------------
    def close(self) -> None:
        """释放存储连接；status() 这类一次性调用结束后由调用方关闭。"""
        self.builder.store.close()

    def step(self, force_full: bool = False) -> IndexReport:
        with self.tracer.span("indexer.step", force_full=force_full,
                              watch=self.s.index_watch_interval) as sp:
            need_full = force_full or (
                time.time() - self._last_full > self.s.index_full_rebuild_interval)
            rep = self.builder.full_rebuild() if need_full else self.builder.incremental()
            if need_full:
                self._last_full = time.time()
            sp.set(mode=rep.mode, added=rep.added, modified=rep.modified,
                   deleted=rep.deleted, duration_ms=round(rep.duration_ms, 1),
                   index_version=rep.index_version)
            self._last_report = rep.as_dict()
            self.builder.store.set_meta("service_last_report", json.dumps(self._last_report))
            self.builder.store.set_meta("service_heartbeat", str(time.time()))
            return rep

    # ---------------- 常驻 ----------------
    def serve(self, once: bool = False, max_cycles: int | None = None) -> None:
        lock = None
        if not once:
            lock = FileLock(self.s.data_dir / "service.lock", timeout=0.0)
            try:
                lock.acquire()
            except LockBusy:
                log.error("已有索引服务在运行（%s），本次退出", lock.path)
                print(f"[indexer] 已有服务在运行（{lock.path}），退出")
                return
        try:
            if once:
                rep = self.step(force_full=True)
                print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=2))
                return
            self._last_full = 0.0
            cycle = 0
            log.info("索引服务启动 repo=%s interval=%ss full_every=%ss",
                     self.s.repo_root, self.s.index_watch_interval,
                     self.s.index_full_rebuild_interval)
            print(f"[indexer] watch={self.s.repo_root} interval={self.s.index_watch_interval}s "
                  f"full_every={self.s.index_full_rebuild_interval}s")
            stop_flag = self.s.data_dir / "stop.flag"
            while True:
                if stop_flag.exists():
                    stop_flag.unlink(missing_ok=True)
                    log.info("检测到 stop.flag，索引服务退出")
                    return
                try:
                    rep = self.step()
                    if rep.added or rep.modified or rep.deleted or rep.mode == "full":
                        log.info("index %s +%s/~%s/-%s sym=%s edge=%s v=%s %.0fms",
                                 rep.mode, rep.added, rep.modified, rep.deleted,
                                 rep.symbols, rep.edges, rep.index_version, rep.duration_ms)
                except Exception:  # noqa: BLE001 - 常驻服务不能因单次失败退出
                    log.exception("索引 step 失败，下一轮重试")
                cycle += 1
                if max_cycles and cycle >= max_cycles:
                    return
                time.sleep(max(0.5, self.s.index_watch_interval))
        except KeyboardInterrupt:
            log.info("索引服务收到中断，退出")
        finally:
            if lock is not None:
                lock.release()

    def status(self) -> dict:
        store = self.builder.store
        raw = store.get_meta("service_last_report")
        hb = store.get_meta("service_heartbeat")
        try:
            heartbeat = float(hb) if hb else None
        except (TypeError, ValueError):
            heartbeat = None
        try:
            last_report = json.loads(raw) if raw else None
        except (TypeError, ValueError):
            last_report = None
        # 常驻服务心跳有效时由服务负责文件增量，状态查询直接读取索引元数据。
        fresh_window = max(2.0 * self.s.index_watch_interval, 10.0)
        watch_active = heartbeat is not None and (time.time() - heartbeat) <= fresh_window
        verify = self.builder.verify_from_meta() if watch_active else self.builder.verify()
        return {
            "index_version": store.get_meta("index_version"),
            "indexed_at": store.get_meta("indexed_at"),
            "heartbeat": heartbeat,
            "watch_active": watch_active,
            "last_report": last_report,
            "verify": verify,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="repopilot.indexer", description="RepoPilot 索引服务")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--once", action="store_true", help="只做一次全量")
    ap.add_argument("--status", action="store_true", help="打印状态并退出")
    ap.add_argument("--watch-interval", type=float, default=None)
    ap.add_argument("--full-every", type=float, default=None)
    ap.add_argument("--max-cycles", type=int, default=None)
    a = ap.parse_args(argv)

    try:
        s = Settings.load(a.repo, a.data)
    except Exception as exc:  # noqa: BLE001
        print(f"[indexer] 配置加载失败：{type(exc).__name__}: {exc}")
        return 2
    if a.watch_interval:
        s.index_watch_interval = max(0.5, a.watch_interval)
    if a.full_every:
        s.index_full_rebuild_interval = max(60.0, a.full_every)

    svc = IndexService(s)
    if a.status:
        print(json.dumps(svc.status(), ensure_ascii=False, indent=2))
        return 0
    svc.serve(once=a.once, max_cycles=a.max_cycles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
