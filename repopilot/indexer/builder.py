"""索引构建器：全量 + 增量（按文件 sha1 diff）+ 版本一致性校验。

三条不变式（索引服务的正确性全靠它们）：
1. `index_version` = 所有 (path, sha1) 的确定性哈希。字节级一致 → 版本一致。
2. **边是派生数据**。文件变了只重算它的 raw_refs，边整体重建（纯 join）。
   否则符号 id 一变（行号变化），旧边就悬空，多跳查询会指向不存在的节点。
3. 每次增量后必须校验 `chunks` 与 `vectors` 数量相等，不等即判定索引损坏。
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings
from ..constants import FILE_PREFIX
from .embed import Embedder, get_embedder
from .models import Chunk, Edge, estimate_tokens
from .parser import parse_file, parser_backend
from .store import Store


@dataclass(slots=True)
class IndexReport:
    mode: str
    added: int = 0
    modified: int = 0
    deleted: int = 0
    symbols: int = 0
    chunks: int = 0
    edges: int = 0
    duration_ms: float = 0.0
    index_version: str = ""
    backend: str = ""
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode, "added": self.added, "modified": self.modified,
            "deleted": self.deleted, "symbols": self.symbols, "chunks": self.chunks,
            "edges": self.edges, "duration_ms": round(self.duration_ms, 1),
            "index_version": self.index_version, "backend": self.backend,
            "warnings": self.warnings,
        }


class IndexBuilder:
    def __init__(self, settings: Settings, store: Store | None = None,
                 embedder: Embedder | None = None) -> None:
        self.s = settings
        self.store = store or Store(settings.db_path)
        self.embedder = embedder or get_embedder(
            settings.embed_provider, settings.embed_dim, settings.embed_model,
            settings.llm_api_key, settings.llm_base_url,
        )

    # ---------------- 扫描 ----------------
    def _iter_py_files(self) -> list[Path]:
        root = self.s.repo_root
        excl = set(self.s.index_exclude_dirs)
        out: list[Path] = []
        for p in root.rglob("*.py"):
            parts = set(p.parts)
            if parts & excl:
                continue
            if any(part.startswith(".") and part not in (".",) for part in p.relative_to(root).parts[:-1]):
                continue
            out.append(p)
        return out

    def _scan(self) -> dict[str, tuple[float, int]]:
        res: dict[str, tuple[float, int]] = {}
        for p in self._iter_py_files():
            try:
                st = p.stat()
            except OSError:
                continue
            res[p.relative_to(self.s.repo_root).as_posix()] = (st.st_mtime, st.st_size)
        return res

    # ---------------- 单文件入索引 ----------------
    def _index_file(self, rel: str) -> tuple[int, int]:
        path = self.s.repo_root / rel
        pf = parse_file(path, self.s.repo_root)
        if pf is None:
            return 0, 0
        lines = pf.text.splitlines()
        chunks: list[Chunk] = []
        for sym in pf.symbols:
            body = "\n".join(lines[max(0, sym.start - 1): sym.end])
            if len(body) > 8000:
                body = body[:8000]
            chunks.append(Chunk(
                id=f"{sym.id}-c", symbol_id=sym.id, file=rel,
                start=sym.start, end=sym.end, text=body, tokens=estimate_tokens(body),
            ))

        refs: list[tuple[str, str, str]] = []
        for caller, callee in pf.calls:
            refs.append((caller, callee, "call"))
        for cls, base in pf.inherits:
            refs.append((cls, base, "inherit"))

        self.store.add_file_bundle(
            rel, pf.sha1, path.stat().st_mtime, path.stat().st_size, pf.is_test,
            pf.symbols, refs, [m for _, m in pf.imports], chunks, self._vectors_for(chunks),
        )
        return len(pf.symbols), len(chunks)

    def _vectors_for(self, chunks: list[Chunk]) -> list[tuple[str, int, bytes]]:
        if not chunks:
            return []
        texts = [c.text[:2400] for c in chunks]
        try:
            mat = self.embedder.embed(texts)
        except Exception:  # noqa: BLE001 - 向量失败不能阻断索引
            return []
        return [(c.id, int(v.shape[0]), v.tobytes()) for c, v in zip(chunks, mat)]

    # ---------------- 边重建 ----------------
    def _rebuild_edges(self) -> int:
        symbols = self.store.all_symbols()
        by_name: dict[str, list[tuple[str, str]]] = {}
        by_qual: dict[tuple[str, str], str] = {}
        for s in symbols:
            by_name.setdefault(s["name"], []).append((s["id"], s["file"]))
            by_qual[(s["file"], s["qualname"])] = s["id"]

        edges: list[Edge] = []
        for s in symbols:
            if s["parent"]:
                edges.append(Edge(s["parent"], s["id"], "contains", 1.0))

        for r in self.store.all_raw_refs():
            src = by_qual.get((r["file"], r["caller"]))
            if not src:
                continue                       # 模块级调用：没有归属符号，丢弃
            cands = by_name.get(r["callee"], [])
            if not cands:
                continue                       # 外部库/stdlib：直接丢，避免噪声（RepoGraph 的降噪手段）
            same = [cid for cid, f in cands if f == r["file"] and cid != src]
            pick = same[:2] if same else [cid for cid, _ in cands if cid != src][:3]
            etype = "inherits" if r["kind"] == "inherit" else "calls"
            for cid in pick:
                conf = 1.0 if (len(cands) == 1 or same) else 0.5
                edges.append(Edge(src, cid, etype, conf))

        module_to_file: dict[str, str] = {}
        for f in self.store.file_rows():
            p = f
            if p.endswith(".py"):
                mod = p[:-3].replace("/", ".")
                if mod.endswith(".__init__"):
                    mod = mod[: -len(".__init__")]
                module_to_file[mod] = p
                module_to_file[mod.split(".")[-1]] = p

        for imp in self.store.all_file_imports():
            target = module_to_file.get(imp["module"])
            if target and target != imp["file"]:
                edges.append(Edge(FILE_PREFIX + imp["file"], FILE_PREFIX + target, "imports", 1.0))

        uniq: dict[tuple[str, str, str], Edge] = {}
        for e in edges:
            uniq[(e.src, e.dst, e.type)] = e
        edges = list(uniq.values())
        self.store.replace_edges(edges)
        return len(edges)

    # ---------------- 版本 ----------------
    def compute_version(self) -> str:
        rows = self.store.file_rows()
        payload = "\n".join(f"{p}:{r['sha1']}" for p, r in sorted(rows.items()))
        return hashlib.sha1(payload.encode()).hexdigest()[:16] if payload else "empty"

    def _finalize(self, report: IndexReport) -> IndexReport:
        report.edges = self._rebuild_edges()
        report.index_version = self.compute_version()
        self.store.bump_version(report.index_version)
        st = self.store.stats()
        report.symbols = st["symbols"]
        report.chunks = st["chunks"]
        if st["chunks"] != st["vectors"]:
            report.warnings.append(f"chunks({st['chunks']}) != vectors({st['vectors']})，向量可能缺失（embed 失败）")
        report.backend = parser_backend()
        report.duration_ms = (time.time() - report._t0) * 1000 if hasattr(report, "_t0") else 0.0
        return report

    # ---------------- 入口 ----------------
    def full_rebuild(self) -> IndexReport:
        t0 = time.time()
        rep = IndexReport(mode="full")
        with self.store.batch():
            self.store.clear_index()
            files = self._scan()
            for rel in files:
                try:
                    self._index_file(rel)
                except Exception as exc:  # noqa: BLE001 - 单文件失败不应中断全量
                    rep.warnings.append(f"{rel}: {type(exc).__name__}")
            rep.added = len(files)
            rep = self._finalize(rep)
        rep.duration_ms = (time.time() - t0) * 1000
        return rep

    def incremental(self) -> IndexReport:
        t0 = time.time()
        rep = IndexReport(mode="incremental")
        with self.store.batch():
            current = self._scan()
            stored = self.store.file_rows()

            added = [p for p in current if p not in stored]
            deleted = [p for p in stored if p not in current]
            maybe_modified = [p for p in current if p in stored and
                              (abs(current[p][0] - (stored[p]["mtime"] or 0)) > 1e-6
                               or current[p][1] != (stored[p]["size"] or -1))]

            modified: list[str] = []
            for rel in maybe_modified:
                try:
                    raw = (self.s.repo_root / rel).read_bytes()
                except OSError:
                    continue
                if hashlib.sha1(raw).hexdigest() != stored[rel]["sha1"]:
                    modified.append(rel)

            for rel in deleted:
                self.store.delete_file_cascade(rel)
            for rel in modified:
                self.store.delete_file_cascade(rel)
            for rel in added + modified:
                try:
                    self._index_file(rel)
                except Exception as exc:  # noqa: BLE001
                    rep.warnings.append(f"{rel}: {type(exc).__name__}")

            rep.added, rep.modified, rep.deleted = len(added), len(modified), len(deleted)
            rep = self._finalize(rep)
        rep.duration_ms = (time.time() - t0) * 1000
        return rep

    def verify(self) -> dict:
        """index_version 一致性校验：索引与工作区是否同一状态。"""
        current = self._scan()
        stored = self.store.file_rows()
        changed, missing, extra = [], [], []
        for rel, (mtime, size) in current.items():
            row = stored.get(rel)
            if row is None:
                missing.append(rel)
                continue
            if size != (row["size"] or -1) or abs(mtime - (row["mtime"] or 0)) > 1e-6:
                try:
                    raw = (self.s.repo_root / rel).read_bytes()
                    if hashlib.sha1(raw).hexdigest() != row["sha1"]:
                        changed.append(rel)
                except OSError:
                    pass
        for rel in stored:
            if rel not in current:
                extra.append(rel)
        st = self.store.stats()
        version_ok = (not changed) and (not missing) and (not extra)
        return {
            "consistent": bool(version_ok and st["chunks"] == st["vectors"]),
            "index_version": self.store.get_meta("index_version"),
            "indexed_at": self.store.get_meta("indexed_at"),
            "changed": changed[:20], "missing": missing[:20], "deleted": extra[:20],
            "counts": st,
            "parser_backend": parser_backend(),
            "embedder": self.embedder.name,
        }

    def ensure_index(self) -> IndexReport:
        """查询前的守卫：版本不一致就先增量补。"""
        if self.store.get_meta("index_version") is None:
            return self.full_rebuild()
        check = self.verify()
        if not check["consistent"]:
            return self.incremental()
        rep = IndexReport(mode="noop", index_version=check["index_version"] or "")
        rep.symbols = check["counts"]["symbols"]
        rep.chunks = check["counts"]["chunks"]
        rep.edges = check["counts"]["edges"]
        rep.backend = check["parser_backend"]
        return rep
