"""语言注册表：文件发现、测试识别、导入键与构建系统的唯一来源。

新增一门语言只需要在这里登记一个 `LanguageSpec`，索引器、检索器、测试执行器
自动获得该语言的文件扫描、符号解析入口与测试约定。解析器的语法实现放在
`indexer/parser.py`，导入解析放在 `indexer/imports.py`，两边都按语言名分派。
"""
from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator


@dataclass(frozen=True, slots=True)
class LanguageSpec:
    name: str
    extensions: tuple[str, ...]
    tree_sitter_module: str | None = None
    test_name_patterns: tuple[re.Pattern[str], ...] = ()
    test_dirs: tuple[str, ...] = ("test", "tests", "__tests__")
    test_content_patterns: tuple[re.Pattern[str], ...] = ()
    line_comment: str = "//"
    block_comment: tuple[str, str] | None = ("/*", "*/")
    string_quotes: tuple[str, ...] = ('"', "'")
    backtick_strings: bool = False

    def is_test_name(self, name: str) -> bool:
        return any(p.search(name) for p in self.test_name_patterns)

    def is_test_content(self, text: str) -> bool:
        return any(p.search(text) for p in self.test_content_patterns)


LANGUAGES: dict[str, LanguageSpec] = {
    "python": LanguageSpec(
        name="python",
        extensions=(".py", ".pyi"),
        tree_sitter_module="tree_sitter_python",
        test_name_patterns=(
            re.compile(r"^test_.*\.pyi?$"),
            re.compile(r"^.*_test\.pyi?$"),
            re.compile(r"^conftest\.py$"),
        ),
        test_dirs=("test", "tests", "__tests__"),
        test_content_patterns=(re.compile(r"^[ \t]*def[ \t]+test_\w+", re.M),),
        line_comment="#",
        block_comment=None,
        string_quotes=('"""', "'''", '"', "'"),
    ),
    "java": LanguageSpec(
        name="java",
        extensions=(".java",),
        tree_sitter_module="tree_sitter_java",
        test_name_patterns=(
            re.compile(r"^Test[A-Z].*\.java$"),
            re.compile(r".*Tests?\.java$"),
            re.compile(r".*TestCase\.java$"),
            re.compile(r".*IT\.java$"),
        ),
        test_content_patterns=(
            re.compile(r"@Test\b"),
            re.compile(r"org\.junit"),
            re.compile(r"org\.testng"),
        ),
        line_comment="//",
        block_comment=("/*", "*/"),
        string_quotes=('"""', '"', "'"),
    ),
    "c": LanguageSpec(
        name="c",
        extensions=(".c", ".h"),
        tree_sitter_module="tree_sitter_c",
        test_name_patterns=(
            re.compile(r"^test_.*\.(?:c|h)$"),
            re.compile(r"^.*_test\.(?:c|h)$"),
        ),
        test_content_patterns=(),
        line_comment="//",
        block_comment=("/*", "*/"),
        string_quotes=('"', "'"),
    ),
    "go": LanguageSpec(
        name="go",
        extensions=(".go",),
        tree_sitter_module="tree_sitter_go",
        test_name_patterns=(re.compile(r"^.*_test\.go$"),),
        test_content_patterns=(re.compile(r"^func[ \t]+Test\w+[ \t]*\(", re.M),),
        line_comment="//",
        block_comment=("/*", "*/"),
        string_quotes=('"', "'"),
        backtick_strings=True,
    ),
}

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ext: spec.name for spec in LANGUAGES.values() for ext in spec.extensions
}
SOURCE_EXTENSIONS: tuple[str, ...] = tuple(sorted(EXTENSION_TO_LANGUAGE))


def language_for_path(path: str | Path) -> str | None:
    suffix = Path(path).suffix.lower()
    return EXTENSION_TO_LANGUAGE.get(suffix)


def is_source_file(path: str | Path) -> bool:
    return language_for_path(path) is not None


def source_extensions() -> tuple[str, ...]:
    return SOURCE_EXTENSIONS


def iter_language_specs() -> Iterator[LanguageSpec]:
    return iter(LANGUAGES.values())


def is_test_path(rel: str | Path) -> bool:
    """按目录约定与文件名约定识别测试文件，跨语言统一判断。"""
    p = Path(rel)
    parts = tuple(x.lower() for x in p.parts[:-1])
    if any(part in ("test", "tests", "__tests__") for part in parts):
        return True
    name = p.name
    lang = language_for_path(p)
    if lang:
        return LANGUAGES[lang].is_test_name(name)
    return any(spec.is_test_name(name) for spec in LANGUAGES.values())


def is_test_file(rel: str, text: str, lang: str) -> bool:
    """路径约定优先，其次看内容里的测试标记。"""
    if is_test_path(rel):
        return True
    spec = LANGUAGES.get(lang)
    return bool(spec and spec.is_test_content(text))


def iter_source_files(
    root: Path,
    exclude_dirs: Iterable[str] = (),
    max_files: int = 20_000,
) -> Iterator[Path]:
    """按稳定的字典序产出仓库内的源码文件，跳过内部目录、排除目录与符号链接。"""
    import os

    root = Path(root).resolve()
    excl = set(exclude_dirs) | {".git", ".repopilot"}
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in excl and not d.startswith(".") and not (Path(dirpath) / d).is_symlink()
        )
        for name in sorted(filenames):
            if not is_source_file(name):
                continue
            path = Path(dirpath) / name
            if path.is_symlink():
                continue
            seen += 1
            if seen > max_files:
                return
            yield path


LANGUAGE_LABELS: dict[str, str] = {
    "python": "Python",
    "java": "Java",
    "c": "C",
    "go": "Go",
}


def language_label(lang: str) -> str:
    return LANGUAGE_LABELS.get(lang, lang or "未知")


def group_paths_by_language(paths: Iterable[str | Path]) -> dict[str, list[str]]:
    """把文件按语言分组，保持输入顺序；未登记语言的文件跳过。"""
    groups: dict[str, list[str]] = {}
    for rel in paths:
        text = str(rel).replace("\\", "/")
        lang = language_for_path(text)
        if lang is None:
            continue
        groups.setdefault(lang, []).append(text)
    return groups


def languages_of(paths: Iterable[str | Path]) -> list[str]:
    return list(group_paths_by_language(paths))


def module_aliases(rel: str, lang: str) -> set[str]:
    """一个文件在导入语句里可能出现的全部名字。

    Python 用点分模块；Java 用全限定类名；Go 用包目录；C 用头文件路径。
    索引器把这批别名倒排成 名字 -> 文件，导入边按名字直接命中。
    """
    rel = rel.replace("\\", "/")
    if lang == "python":
        if not rel.endswith((".py", ".pyi")):
            return set()
        stem = rel.rsplit(".", 1)[0]
        dotted = stem.replace("/", ".")
        aliases = {dotted}
        if dotted.endswith(".__init__"):
            aliases.add(dotted[: -len(".__init__")])
        return {a for a in aliases if a}
    if lang == "java":
        if not rel.endswith(".java"):
            return set()
        stem = rel[:-5]
        aliases = {stem.replace("/", ".")}
        parts = stem.split("/")
        if "java" in parts:
            index = len(parts) - 1 - parts[::-1].index("java")
            if index + 1 < len(parts):
                aliases.add(".".join(parts[index + 1:]))
        return {a for a in aliases if a}
    if lang == "c":
        directory = posixpath.dirname(rel)
        base = posixpath.basename(rel)
        return {rel, base, posixpath.join(directory, base) if directory else base}
    if lang == "go":
        directory = posixpath.dirname(rel)
        return {directory or "."}
    return set()
