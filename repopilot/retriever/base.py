"""检索层公共类型。

Evidence 里刻意保留 `route`：所有消融实验的归因、所有"为什么召回了这条"的解释，
都只能从这一个字段来。没有 route 的检索系统无法调试。
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field


@dataclass(slots=True)
class Evidence:
    chunk_id: str
    symbol_id: str
    file: str
    start: int
    end: int
    label: str            # 符号限定名
    route: str            # symbol | bm25 | vector | graph | sbfl
    score: float = 0.0
    reason: str = ""
    text: str = ""
    tokens: int = 0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id, "symbol_id": self.symbol_id, "file": self.file,
            "start": self.start, "end": self.end, "label": self.label, "route": self.route,
            "score": round(self.score, 4), "reason": self.reason, "tokens": self.tokens,
        }

    @property
    def loc(self) -> str:
        return f"{self.file}:{self.start}-{self.end}"


@dataclass(slots=True)
class FileHit:
    file: str
    score: float
    routes: list[str]
    symbols: list[str]
    tokens: int = 0

    def as_dict(self) -> dict:
        return {"file": self.file, "score": round(self.score, 4),
                "routes": self.routes, "symbols": self.symbols[:5],
                "tokens": self.tokens}


def chunk_row_to_evidence(row: sqlite3.Row, route: str, score: float, reason: str = "") -> Evidence:
    return Evidence(
        chunk_id=row["id"], symbol_id=row["symbol_id"], file=row["file"],
        start=row["start"], end=row["end"], label=row["symbol_id"],
        route=route, score=score, reason=reason, text=row["text"],
        tokens=row["tokens"] or 0,
    )
