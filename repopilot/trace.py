"""轻量 trace 记录器。

为什么不用 opentelemetry-sdk 直接依赖：单人项目里 sdk 的初始化成本 > 收益，
但 span 的数据模型必须与 OTel 对齐，否则以后接 Jaeger/Tempo 要重写。

输出格式与 OTel 的 Span 一一对应：
    trace_id / span_id / parent_span_id / name / start_ns / end_ns / attributes / events / status
如果安装了 opentelemetry-sdk 且设置了 OTEL_EXPORTER_OTLP_ENDPOINT，会额外导出。
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .logging import get_logger

log = get_logger("repopilot.trace")

_local = threading.local()


def _hex(n: int) -> str:
    return uuid.uuid4().hex[: n]


class Span:
    __slots__ = ("trace_id", "span_id", "parent_id", "name", "start_ns", "end_ns",
                 "attributes", "events", "status", "error")

    def __init__(self, trace_id: str, span_id: str, parent_id: str | None, name: str) -> None:
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_id = parent_id
        self.name = name
        self.start_ns = time.time_ns()
        self.end_ns: int | None = None
        self.attributes: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.status = "OK"
        self.error: str | None = None

    def set(self, **attrs: Any) -> "Span":
        self.attributes.update(attrs)
        return self

    def event(self, name: str, **attrs: Any) -> None:
        self.events.append({"name": name, "ts_ns": time.time_ns(), "attributes": attrs})

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id, "span_id": self.span_id,
            "parent_span_id": self.parent_id, "name": self.name,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns or time.time_ns(),
            "duration_ms": round(((self.end_ns or time.time_ns()) - self.start_ns) / 1e6, 3),
            "attributes": self.attributes, "events": self.events,
            "status": self.status, "error": self.error,
        }


class Tracer:
    """一个 trace 一个 JSONL 文件，便于回放（front-end 直接按行读）。"""

    def __init__(self, out_dir: Path, export_otlp: bool = False) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._otlp = None
        if export_otlp:
            self._otlp = _try_otlp()

    # ---- trace 生命周期 ----
    def new_trace(self) -> str:
        tid = _hex(32)
        _local.trace_id = tid
        _local.stack = []
        path = self.out_dir / f"{tid}.jsonl"
        path.touch()
        with self._lock:
            (self.out_dir / "index.jsonl").open("a", encoding="utf-8").write(
                json.dumps({"trace_id": tid, "start_ns": time.time_ns()}) + "\n"
            )
        return tid

    @property
    def trace_id(self) -> str:
        return getattr(_local, "trace_id", "0" * 32)

    def _path(self) -> Path:
        return self.out_dir / f"{self.trace_id}.jsonl"

    # ---- span ----
    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        stack: list[Span] = getattr(_local, "stack", None) or []
        _local.stack = stack
        parent = stack[-1].span_id if stack else None
        sp = Span(self.trace_id, _hex(16), parent, name)
        sp.attributes.update(attrs)
        stack.append(sp)
        try:
            yield sp
        except Exception as exc:  # noqa: BLE001 - trace 必须吞掉异常只记录
            sp.status = "ERROR"
            sp.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            sp.end_ns = time.time_ns()
            stack.pop()
            self._write(sp)

    def _write(self, sp: Span) -> None:
        line = json.dumps(sp.to_dict(), ensure_ascii=False)
        with self._lock:
            with self._path().open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        if self._otlp is not None:
            try:
                self._otlp(sp.to_dict())
            except Exception:  # noqa: BLE001
                pass


def _try_otlp():
    try:
        from opentelemetry import trace as ot

        tracer = ot.get_tracer("repopilot")

        def export(d: dict[str, Any]) -> None:
            with tracer.start_as_current_span(d["name"]) as s:
                for k, v in d.get("attributes", {}).items():
                    s.set_attribute(k, str(v)[:256])

        return export
    except Exception as exc:  # noqa: BLE001
        log.warning("OpenTelemetry 导出不可用，span 仅落盘 JSONL：%s", exc)
        return None


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    """trace 回放：读出所有 span，按开始时间排序，并建父子树。"""
    spans = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                spans.append(json.loads(line))
    spans.sort(key=lambda s: s["start_ns"])
    by_id = {s["span_id"]: s for s in spans}
    for s in spans:
        s["children"] = [c["span_id"] for c in spans if c.get("parent_span_id") == s["span_id"]]
        s["depth"] = 0
        p = s.get("parent_span_id")
        while p and p in by_id:
            s["depth"] += 1
            p = by_id[p].get("parent_span_id")
    return spans


def list_traces(out_dir: Path, limit: int = 50) -> list[dict[str, Any]]:
    idx = Path(out_dir) / "index.jsonl"
    if not idx.exists():
        return []
    items = [json.loads(x) for x in idx.read_text(encoding="utf-8").splitlines() if x.strip()]
    items.sort(key=lambda x: x["start_ns"], reverse=True)
    return items[:limit]
