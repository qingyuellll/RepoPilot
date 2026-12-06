"""跨进程文件锁。

审计修复点：索引写入原先没有互斥，API、CLI、常驻服务同时重建会交错写同一个 SQLite 库。
PID 文件也不是锁：进程崩溃后残留会挡住下一次启动，进程号复用还会误判。
这里用操作系统级文件锁：进程退出（含崩溃）时由内核自动释放。
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .logging import get_logger

log = get_logger("repopilot.locking")


class LockBusy(RuntimeError):
    """锁被其他进程持有。"""


class FileLock:
    def __init__(self, path: Path, timeout: float = 60.0) -> None:
        self.path = Path(path)
        self.timeout = max(0.0, timeout)
        self._fh = None

    def acquire(self) -> "FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.path.open("a+b")
        if fh.tell() == 0:
            fh.write(b"\0")
            fh.flush()
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self._try_lock(fh)
                self._fh = fh
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    fh.close()
                    raise LockBusy(f"锁被占用: {self.path}")
                time.sleep(0.1)

    @staticmethod
    def _try_lock(fh) -> None:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    @staticmethod
    def _unlock(fh) -> None:
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        self._unlock(fh)
        fh.close()

    def __enter__(self) -> "FileLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


@contextmanager
def index_lock(data_dir: Path, timeout: float = 60.0) -> Iterator[FileLock]:
    lock = FileLock(Path(data_dir) / "index.lock", timeout=timeout)
    with lock:
        yield lock


@contextmanager
def service_lock(data_dir: Path, timeout: float = 0.0) -> Iterator[FileLock]:
    """常驻服务互斥。timeout=0 表示"已有服务就立刻失败"，不排队。"""
    lock = FileLock(Path(data_dir) / "service.lock", timeout=timeout)
    with lock:
        yield lock
