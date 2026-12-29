"""轻量 trace 记录器。

为什么不用 opentelemetry-sdk 直接依赖：单人项目里 sdk 的初始化成本 > 收益，
但 span 的数据模型必须与 OTel 对齐，否则以后接 Jaeger/Tempo 要重写。

输出格式与 OTel 的 Span 一一对应：
    trace_id / span_id / parent_span_id / name / start_ns / end_ns / attributes / events / status
如果安装了 opentelemetry-sdk 且设置了 OTEL_EXPORTER_OTLP_ENDPOINT，会额外导出。
"""
from __future__ import annotations

import json
import os
import re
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

    def __init__(self, out_dir: Path, export_otlp: bool = False,
                 otel_endpoint: str | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._otlp = None
        if otel_endpoint:
            # OTel SDK 从环境变量读端点；显式配置时补上，避免只写 JSONL
            import os

            os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", otel_endpoint)
            export_otlp = True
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
            with (self.out_dir / "index.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"trace_id": tid, "start_ns": time.time_ns()}) + "\n")
        return tid

    def use_trace(self, trace_id: str) -> None:
        """在当前线程绑定已有 trace，用于审批恢复等跨线程续写同一条轨迹。"""
        _local.trace_id = trace_id
        _local.stack = []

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


_OTLP_EXPORT = None
_OTLP_TRIED = False


def _try_otlp():
    global _OTLP_EXPORT, _OTLP_TRIED
    if _OTLP_TRIED:
        return _OTLP_EXPORT
    _OTLP_TRIED = True
    try:
        from opentelemetry import trace as ot
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except Exception as exc:  # noqa: BLE001 - 缺 SDK 或导出器时保留 JSONL
        log.warning(
            "OpenTelemetry 导出不可用（需要 opentelemetry-sdk 与 opentelemetry-exporter-otlp），span 仅落盘 JSONL：%s",
            exc)
        return None
    try:
        provider = TracerProvider()
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        ot.set_tracer_provider(provider)
        tracer = ot.get_tracer("repopilot")

        def export(d: dict[str, Any]) -> None:
            attrs = {k: str(v)[:256] for k, v in (d.get("attributes") or {}).items()}
            span = tracer.start_span(d["name"], start_time=d.get("start_ns"), attributes=attrs)
            span.end(end_time=d.get("end_ns"))

        _OTLP_EXPORT = export
    except Exception as exc:  # noqa: BLE001
        log.warning("OpenTelemetry 导出初始化失败，span 仅落盘 JSONL：%s", exc)
        _OTLP_EXPORT = None
    return _OTLP_EXPORT


def read_trace(path: str | Path, max_spans: int = 50_000) -> list[dict[str, Any]]:
    """trace 回放：读出所有 span，按开始时间排序，并建父子树。

    坏行跳过而不是让整个回放 500；父子链用 visited 集合防环（手工编辑/损坏的 trace 不应死循环）。
    """
    spans: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("trace 行损坏，已跳过：%s", exc)
                continue
            if isinstance(row, dict) and row.get("span_id"):
                spans.append(row)
            if len(spans) >= max_spans:
                log.warning("trace 超过 %s 个 span，后续行已忽略", max_spans)
                break

    spans.sort(key=lambda s: s.get("start_ns", 0))
    by_id = {s["span_id"]: s for s in spans}
    children: dict[str, list[str]] = {}
    for s in spans:
        parent = s.get("parent_span_id")
        if parent:
            children.setdefault(parent, []).append(s["span_id"])
    for s in spans:
        s["children"] = children.get(s["span_id"], [])
        depth = 0
        seen = {s["span_id"]}
        parent = s.get("parent_span_id")
        while parent and parent in by_id and parent not in seen:
            seen.add(parent)
            depth += 1
            parent = by_id[parent].get("parent_span_id")
        s["depth"] = depth
    return spans


def list_traces(out_dir: Path, limit: int = 50) -> list[dict[str, Any]]:
    idx = Path(out_dir) / "index.jsonl"
    if not idx.exists():
        return []
    limit = max(1, min(int(limit), 1_000))
    items: list[dict[str, Any]] = []
    for line in idx.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            log.warning("trace 索引行损坏，已跳过：%s", exc)
            continue
        if isinstance(row, dict) and row.get("trace_id"):
            items.append(row)
    items.sort(key=lambda x: x.get("start_ns", 0), reverse=True)
    return items[:limit]


def prune_traces(out_dir: Path, retention_days: int) -> int:
    """按保留期删除旧 trace 文件，并原子重写索引。返回删除的 trace 数。"""
    out = Path(out_dir)
    idx = out / "index.jsonl"
    if not idx.exists():
        return 0
    cutoff = time.time_ns() - max(1, retention_days) * 86_400 * 1_000_000_000
    keep: list[dict[str, Any]] = []
    removed = 0
    for line in idx.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        tid = row.get("trace_id") if isinstance(row, dict) else None
        if not isinstance(tid, str) or not re.fullmatch(r"[0-9a-f]{32}", tid):
            continue
        if int(row.get("start_ns", 0)) >= cutoff:
            keep.append(row)
            continue
        path = out / f"{tid}.jsonl"
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            log.warning("删除旧 trace 失败 %s：%s", path, exc)
            keep.append(row)
            continue
        removed += 1
    tmp = idx.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep),
                   encoding="utf-8")
    os.replace(tmp, idx)
    return removed
