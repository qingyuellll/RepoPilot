"""索引服务：**独立进程**。

为什么必须独立：索引是 CPU/IO 密集、可离线批量、脏了可以重建；
Agent 进程是 IO 等待型、要求低延迟、不能因为一次全量重建卡住。
两者放一个进程里，一次大仓库重建就能让 API handler 超时。

职责：
1. 每 `watch_interval` 秒做一次增量（按 sha1 diff）；
2. 每 `full_rebuild_interval` 秒做一次全量重建（清掉增量累积的悬挂数据）；
3. 写心跳与最近报告，供 API/前端读取；
4. 文件锁防止起两个服务互相踩。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from ..config import Settings
from ..trace import Tracer
from .builder import IndexBuilder, IndexReport


def _pid_alive(pid: int) -> bool:
    try:
        if os.name == "nt":
            import ctypes

            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if not h:
                return False
            ctypes.windll.kernel32.CloseHandle(h)
            return True
        os.kill(pid, 0)
        return True
    except Exception:  # noqa: BLE001
        return False


class IndexService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or Settings.load()
        self.builder = IndexBuilder(self.s)
        self.tracer = Tracer(self.s.trace_dir)
        self.lock_path = self.s.data_dir / "indexer.lock"
        self._last_full = 0.0
        self._last_report: dict = {}

    # ---------------- 单步 ----------------
    def step(self, force_full: bool = False) -> IndexReport:
        with self.tracer.span("indexer.step", force_full=force_full,
                              watch=self.s.index_watch_interval) as sp:
            need_full = force_full or (time.time() - self._last_full > self.s.index_full_rebuild_interval)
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
        if not once and not self._acquire_lock():
            print(f"[indexer] 已有服务在运行（{self.lock_path}），退出", file=sys.stderr)
            return
        try:
            self._write_lock()
            if once:
                rep = self.step(force_full=True)
                print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=2))
                return
            self._last_full = 0.0
            cycle = 0
            print(f"[indexer] watch={self.s.repo_root} interval={self.s.index_watch_interval}s "
                  f"full_every={self.s.index_full_rebuild_interval}s")
            while True:
                for path in self.s.data_dir.glob("stop.flag"):
                    path.unlink(missing_ok=True)
                    print("[indexer] stop.flag 检测到，退出")
                    return
                try:
                    rep = self.step()
                    if rep.added or rep.modified or rep.deleted or rep.mode == "full":
                        print(f"[indexer] {rep.mode} +{rep.added}/~{rep.modified}/-{rep.deleted} "
                              f"sym={rep.symbols} edge={rep.edges} v={rep.index_version} "
                              f"{rep.duration_ms:.0f}ms")
                except Exception as exc:  # noqa: BLE001 - 常驻服务不能因单次失败退出
                    print(f"[indexer] step failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                cycle += 1
                if max_cycles and cycle >= max_cycles:
                    return
                time.sleep(self.s.index_watch_interval)
        finally:
            self.lock_path.unlink(missing_ok=True)

    def _acquire_lock(self) -> bool:
        if not self.lock_path.exists():
            return True
        try:
            pid = int(self.lock_path.read_text().strip() or "0")
        except ValueError:
            return True
        return not _pid_alive(pid)

    def _write_lock(self) -> None:
        self.lock_path.write_text(str(os.getpid()))

    def status(self) -> dict:
        raw = self.builder.store.get_meta("service_last_report")
        hb = self.builder.store.get_meta("service_heartbeat")
        return {
            "index_version": self.builder.store.get_meta("index_version"),
            "indexed_at": self.builder.store.get_meta("indexed_at"),
            "heartbeat": float(hb) if hb else None,
            "last_report": json.loads(raw) if raw else None,
            "verify": self.builder.verify(),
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

    s = Settings.load(a.repo, a.data)
    if a.watch_interval:
        s.index_watch_interval = a.watch_interval
    if a.full_every:
        s.index_full_rebuild_interval = a.full_every

    svc = IndexService(s)
    if a.status:
        print(json.dumps(svc.status(), ensure_ascii=False, indent=2))
        return 0
    svc.serve(once=a.once, max_cycles=a.max_cycles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
