"""索引层的核心数据结构。

关键约束：**最小可检索单元是 Symbol（函数/类），不是行、不是整文件。**
依据：AutoCodeRover 证明 AST 粒度检索优于字符串检索；RepoGraph 的行级图在规模上反噬。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


def short_id(*parts: str) -> str:
    h = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return h


@dataclass(slots=True)
class Symbol:
    id: str
    file: str            # 相对仓库根的 posix 路径
    name: str            # 短名，如 update
    qualname: str        # 限定名，如 UserService.update
    kind: str            # function | class | method
    start: int           # 1-based, 含
    end: int             # 1-based, 含
    signature: str = ""
    docstring: str = ""
    parent: str | None = None   # 所属类的 symbol id

    @property
    def label(self) -> str:
        return f"{self.qualname} ({self.file}:{self.start}-{self.end})"


@dataclass(slots=True)
class Edge:
    src: str             # symbol id 或 file 路径（type=imports 时）
    dst: str
    type: str            # calls | imports | inherits | contains | tests
    confidence: float = 1.0   # 静态可判定=1.0，启发式=0.5


@dataclass(slots=True)
class Chunk:
    id: str
    symbol_id: str
    file: str
    start: int
    end: int
    text: str
    tokens: int          # 粗估，用于预算裁剪

    @property
    def header(self) -> str:
        return f"# {self.file}:{self.start}-{self.end}"


@dataclass(slots=True)
class ParsedFile:
    path: str
    sha1: str
    lang: str
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[tuple[str, str]] = field(default_factory=list)   # (src_file, module)
    calls: list[tuple[str, str]] = field(default_factory=list)     # (caller_label, callee_name)
    inherits: list[tuple[str, str]] = field(default_factory=list)  # (class_name, base_name)
    is_test: bool = False
    text: str = ""


def estimate_tokens(text: str) -> int:
    """粗估 token：中文按 1 字 ≈ 1 token，英文按 4 字符 ≈ 1 token。"""
    cn = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cn + max(1, (len(text) - cn) // 4)
