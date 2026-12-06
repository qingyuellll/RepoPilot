"""仓库路径规则：越界防护与统一导出。

扫描与测试文件识别已经按语言收敛到 `languages.py`；这里保留路径安全边界，
并把常用入口转出，调用方只依赖 pathutil 一个模块。
"""
from __future__ import annotations

from pathlib import Path

from .languages import is_source_file, is_test_path, iter_source_files, language_for_path

INTERNAL_DIRS = frozenset({".git", ".repopilot"})
INTERNAL_FILES = frozenset({".repopilot.patch"})

__all__ = [
    "INTERNAL_DIRS", "INTERNAL_FILES", "is_internal_rel", "is_source_file",
    "is_test_path", "iter_source_files", "language_for_path", "resolve_under",
    "display_path",
]


def is_internal_rel(rel: str | Path) -> bool:
    parts = Path(rel).parts
    return any(part in INTERNAL_DIRS for part in parts) or Path(rel).name in INTERNAL_FILES


def resolve_under(root: Path, rel: str | Path) -> Path:
    """把相对路径解析到 root 之下。绝对路径、`..` 越界、内部目录都拒绝。"""
    raw = Path(rel)
    if raw.is_absolute():
        raise ValueError(f"只接受相对路径: {rel}")
    root = Path(root).resolve()
    target = (root / raw).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"路径越界，拒绝访问: {rel}")
    if is_internal_rel(target.relative_to(root)):
        raise ValueError(f"拒绝访问内部路径: {rel}")
    return target


def display_path(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()
