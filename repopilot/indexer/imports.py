"""导入边解析：把各语言的 import 字符串映射到仓库内的文件。

Python 用点分模块名；Java 用全限定类名；Go 用包导入路径；C 用头文件路径。
一个 `ImportResolver` 在索引构建时预计算倒排表，几十万条导入也能线性解析。
"""
from __future__ import annotations

import posixpath
from typing import Iterable

from ..languages import language_for_path, module_aliases


class ImportResolver:
    def __init__(self, files: Iterable[str]) -> None:
        self.files = sorted(set(files))
        self.by_alias: dict[str, set[str]] = {}
        self.go_by_dir: dict[str, set[str]] = {}
        self.by_basename: dict[str, set[str]] = {}
        for path in self.files:
            lang = language_for_path(path)
            if lang is None:
                continue
            for alias in module_aliases(path, lang):
                self.by_alias.setdefault(alias, set()).add(path)
            base = posixpath.basename(path)
            self.by_basename.setdefault(base, set()).add(path)
            if lang == "go":
                directory = posixpath.dirname(path) or "."
                self.go_by_dir.setdefault(directory, set()).add(path)

    def resolve(self, importer: str, module: str, max_targets: int = 4) -> list[str]:
        lang = language_for_path(importer)
        module = (module or "").strip()
        if lang is None or not module:
            return []
        if lang == "java":
            return self._resolve_java(module, max_targets)
        if lang == "go":
            return self._resolve_go(module, max_targets)
        if lang == "c":
            return self._resolve_c(importer, module, max_targets)
        return self._resolve_python(module, max_targets)

    # ---------------- 分语言 ----------------
    def _resolve_python(self, module: str, limit: int) -> list[str]:
        hits = self.by_alias.get(module, set())
        return sorted(hits)[:limit]

    def _resolve_java(self, module: str, limit: int) -> list[str]:
        if module.endswith(".*"):
            prefix = module[:-2] + "."
            hits = {f for alias, files in self.by_alias.items()
                    if alias.startswith(prefix) for f in files}
            return sorted(hits)[:limit]
        return sorted(self.by_alias.get(module, set()))[:limit]

    def _resolve_go(self, module: str, limit: int) -> list[str]:
        directory = module.strip("/")
        best: str | None = None
        for candidate in self.go_by_dir:
            if candidate == ".":
                continue
            if directory == candidate or directory.endswith("/" + candidate):
                if best is None or len(candidate) > len(best):
                    best = candidate
        if best is None:
            return []
        return sorted(self.go_by_dir.get(best, set()))[:limit]

    def _resolve_c(self, importer: str, include: str, limit: int) -> list[str]:
        include = include.strip().replace("\\", "/")
        local = posixpath.normpath(posixpath.join(posixpath.dirname(importer), include))
        hits: list[str] = []
        if local in self.files and local != importer:
            hits.append(local)
        if include in self.by_alias:
            hits.extend(sorted(self.by_alias[include]))
        hits.extend(sorted(self.by_basename.get(posixpath.basename(include), [])))
        out: list[str] = []
        for path in hits:
            if path != importer and path not in out:
                out.append(path)
            if len(out) >= limit:
                break
        return out
