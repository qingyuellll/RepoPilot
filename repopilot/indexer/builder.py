"""索引构建器：全量 + 增量（按文件 sha1 diff）+ 版本一致性校验。

三条不变式：
1. `index_version` = 文件 sha1 + 解析器版本 + 向量模型签名的确定性哈希。
   任一项变化都意味着索引已经不是当前程序能解释的索引。
2. 边是派生数据。文件变了只重算它的 raw_refs，边整体重建（纯 join）。
   否则符号 id 一变（行号变化），旧边就悬空，多跳查询会指向不存在的节点。
3. `chunks` 与 `vectors` 的覆盖关系必须可修复。向量化失败时明确标记为
   `unavailable`，校验不会因此无限触发增量重建；恢复后下一次全量或文件变更会补齐。

审计修复点：
- 文件扫描使用 `languages.iter_source_files`，覆盖 Python / Java / C / Go。
- 索引写入全程持有跨进程文件锁，API、CLI、常驻服务不会交错写同一个库。
- 向量维度与模型签名不一致时重建，而不是让新旧向量混在一起。
- 解析失败的文件仍写入 files 表，避免"每次都判定缺失"的死循环。
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings
from ..constants import FILE_PREFIX
from ..locking import index_lock
from ..logging import get_logger
from ..languages import language_for_path
from ..pathutil import iter_source_files
from .embed import Embedder, get_embedder
from .imports import ImportResolver
from .models import Chunk, Edge, estimate_tokens
from .parser import PARSER_VERSION, parse_file, parser_backends
from .store import SCHEMA_VERSION, Store

log = get_logger("repopilot.indexer")


@dataclass(slots=True)
class IndexReport:
    mode: str
    added: int = 0
    modified: int = 0
    deleted: int = 0
    symbols: int = 0
    chunks: int = 0
    edges: int = 0
    vectors: int = 0
    duration_ms: float = 0.0
    index_version: str = ""
    build_signature: str = ""
    backend: str = ""
    embedder: str = ""
    vector_status: str = ""
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode, "added": self.added, "modified": self.modified,
            "deleted": self.deleted, "symbols": self.symbols, "chunks": self.chunks,
            "edges": self.edges, "vectors": self.vectors,
            "duration_ms": round(self.duration_ms, 1),
            "index_version": self.index_version, "build_signature": self.build_signature,
            "backend": self.backend, "embedder": self.embedder,
            "vector_status": self.vector_status, "warnings": self.warnings,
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
        self._embed_failed = False
        self._embed_error = ""

    # ---------------- 扫描 ----------------
    def _iter_source_files(self) -> list[Path]:
        return list(iter_source_files(self.s.repo_root, self.s.index_exclude_dirs))

    def _scan(self) -> dict[str, tuple[float, int]]:
        root = self.s.repo_root
        res: dict[str, tuple[float, int]] = {}
        for p in self._iter_source_files():
            try:
                st = p.stat()
            except OSError:
                continue
            res[p.relative_to(root).as_posix()] = (st.st_mtime, st.st_size)
        return res

    # ---------------- 单文件入索引 ----------------
    def _index_file(self, rel: str) -> tuple[int, int, str | None]:
        path = self.s.repo_root / rel
        try:
            pf = parse_file(path, self.s.repo_root)
            st = path.stat()
        except OSError as exc:
            return 0, 0, f"读取失败: {type(exc).__name__}"
        if pf is None:
            # 仍然登记文件，避免 verify 每次都把它当成 missing 而无限增量。
            try:
                raw = path.read_bytes()
                self.store.upsert_file(rel, hashlib.sha1(raw).hexdigest(), st.st_mtime,
                                       st.st_size, language_for_path(rel) or "")
            except OSError:
                pass
            return 0, 0, "解析器无法处理该文件"
        lines = pf.text.splitlines()
        chunks: list[Chunk] = []
        covered: set[int] = set()
        for sym in pf.symbols:
            body = "\n".join(lines[max(0, sym.start - 1): sym.end])
            if len(body) > 8000:
                body = body[:8000]
            chunks.append(Chunk(
                id=f"{sym.id}-c", symbol_id=sym.id, file=rel,
                start=sym.start, end=sym.end, text=body, tokens=estimate_tokens(body),
            ))
            covered.update(range(max(1, sym.start), min(sym.end, len(lines)) + 1))

        # 模块级代码（import、常量、顶层语句、装饰器行）也进入索引。
        # 按连续区间切块，块的 start/end 与真实行号一一对应。
        run_start: int | None = None
        run_end: int | None = None
        for line_no in range(1, len(lines) + 1):
            if line_no in covered:
                if run_start is not None:
                    chunks.append(self._module_chunk(rel, pf.sha1, lines, run_start, run_end))
                    run_start = run_end = None
                continue
            if run_start is None:
                run_start = line_no
            run_end = line_no
        if run_start is not None:
            chunks.append(self._module_chunk(rel, pf.sha1, lines, run_start, run_end))

        refs: list[tuple[str, str, str]] = []
        for caller, callee in pf.calls:
            refs.append((caller, callee, "call"))
        for cls, base in pf.inherits:
            refs.append((cls, base, "inherit"))

        self.store.add_file_bundle(
            rel, pf.sha1, st.st_mtime, st.st_size,
            pf.symbols, refs, [m for _, m in pf.imports], chunks, None,
            lang=pf.lang,
        )
        return len(pf.symbols), len(chunks), None

    @staticmethod
    def _module_chunk(rel: str, sha1: str, lines: list[str],
                      start: int, end: int | None) -> Chunk:
        end = end or start
        body = "\n".join(lines[start - 1:end])
        if len(body) > 8000:
            body = body[:8000]
        return Chunk(
            id=f"{sha1}-module-{start}", symbol_id=f"module:{rel}:{start}",
            file=rel, start=start, end=end, text=body,
            tokens=estimate_tokens(body),
        )

    # ---------------- 向量补齐 ----------------
    def _embed_rows(self, chunks: list, report: IndexReport) -> None:
        """按批向量化待补 chunk，全量重建与增量补齐共用同一条批处理路径。"""
        pending = list(chunks)
        vectors: list[tuple[str, int, bytes]] = []
        for i in range(0, len(pending), 256):
            batch = pending[i:i + 256]
            texts = [c["text"][:2400] for c in batch]
            try:
                mat = self.embedder.embed(texts)
                if (mat.ndim != 2 or mat.shape[0] != len(batch)
                        or (len(batch) and int(mat.shape[1]) != int(self.embedder.dim))):
                    raise ValueError(
                        f"向量形状异常: {mat.shape}，期望 ({len(batch)}, {self.embedder.dim})")
                vectors.extend((c["id"], int(v.shape[0]), v.tobytes()) for c, v in zip(batch, mat))
            except Exception as exc:  # noqa: BLE001
                self._embed_failed = True
                self._embed_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                report.warnings.append(f"向量补建失败: {self._embed_error}")
                break
            if vectors:
                self.store.add_vectors(vectors)
                vectors = []
        if vectors:
            self.store.add_vectors(vectors)

    def _sync_vectors(self, report: IndexReport, fresh: bool) -> None:
        sig = self.embedder.signature
        stored_sig = self.store.get_meta("embed_signature")
        chunks = self.store.all_chunks()
        if not fresh and stored_sig != sig:
            # 模型或维度变化，旧向量全部失效。
            self.store.clear_vectors()
            report.warnings.append(f"向量模型签名由 {stored_sig or '未知'} 变为 {sig}，重建全部向量")
        have = self.store.vector_chunk_ids()
        missing = [c for c in chunks if c["id"] not in have]
        if missing and not self._embed_failed:
            self._embed_rows(missing, report)
        st = self.store.stats()
        if st["chunks"] == st["vectors"]:
            self.store.set_meta("embed_signature", sig)
            self.store.set_meta("vector_status", "ok")
            self.store.set_meta("vector_error", "")
        else:
            status = "unavailable" if self._embed_failed else "partial"
            self.store.set_meta("vector_status", status)
            self.store.set_meta("vector_error", self._embed_error)
            report.warnings.append(
                f"chunks({st['chunks']}) != vectors({st['vectors']})，向量状态 {status}")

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
                continue                       # 外部库/stdlib：直接丢，避免噪声
            same = [cid for cid, f in cands if f == r["file"] and cid != src]
            others = [cid for cid, _ in cands if cid != src and cid not in same]
            pick = same[:2] if same else others[:3]
            etype = "inherits" if r["kind"] == "inherit" else "calls"
            for cid in pick:
                conf = 1.0 if (len(cands) == 1 or same) else 0.5
                edges.append(Edge(src, cid, etype, conf))

        # 导入边按语言解析：Python 模块名、Java 全限定类名、Go 包目录、C 头文件。
        # 解析器只接受唯一命中，同名模块会保留多条候选并取前几个，不随机落到某一个文件。
        resolver = ImportResolver(self.store.file_rows().keys())
        for imp in self.store.all_file_imports():
            for target in resolver.resolve(imp["file"], imp["module"]):
                if target != imp["file"]:
                    edges.append(Edge(FILE_PREFIX + imp["file"], FILE_PREFIX + target,
                                      "imports", 1.0))

        uniq: dict[tuple[str, str, str], Edge] = {}
        for e in edges:
            uniq[(e.src, e.dst, e.type)] = e
        final = list(uniq.values())
        self.store.replace_edges(final)
        return len(final)

    # ---------------- 版本 ----------------
    def _build_signature(self) -> str:
        backends = ",".join(f"{lang}={backend}" for lang, backend
                            in sorted(parser_backends().items()))
        return "|".join((
            f"parser={PARSER_VERSION}:{backends}",
            f"embed={self.embedder.signature}",
            f"schema={SCHEMA_VERSION}",
        ))

    def compute_version(self) -> str:
        rows = self.store.file_rows()
        payload = "\n".join(f"{p}:{r['sha1']}" for p, r in sorted(rows.items()))
        st = self.store.stats()
        payload += (f"\nvectors={st['vectors']}:chunks={st['chunks']}"
                    f":status={self.store.get_meta('vector_status', '') or ''}")
        payload += "\n" + self._build_signature()
        return hashlib.sha1(payload.encode()).hexdigest()[:16]

    def _finalize(self, report: IndexReport, fresh: bool) -> IndexReport:
        report.edges = self._rebuild_edges()
        self._sync_vectors(report, fresh=fresh)
        st = self.store.stats()
        report.symbols = st["symbols"]
        report.chunks = st["chunks"]
        report.vectors = st["vectors"]
        report.vector_status = self.store.get_meta("vector_status", "")
        report.build_signature = self._build_signature()
        self.store.set_meta("build_signature", report.build_signature)
        report.index_version = self.compute_version()
        self.store.bump_version(report.index_version)
        report.backend = ",".join(f"{lang}={backend}" for lang, backend
                                  in sorted(parser_backends().items()))
        report.embedder = self.embedder.signature
        return report

    # ---------------- 入口 ----------------
    def _full_locked(self) -> IndexReport:
        t0 = time.time()
        self._embed_failed = False
        self._embed_error = ""
        rep = IndexReport(mode="full")
        with self.store.batch():
            self.store.clear_index()
            files = self._scan()
            for rel in files:
                try:
                    _, _, warning = self._index_file(rel)
                    if warning:
                        rep.warnings.append(f"{rel}: {warning}")
                except Exception as exc:  # noqa: BLE001 - 单文件失败不应中断全量
                    log.warning("索引文件失败 %s: %s", rel, exc)
                    rep.warnings.append(f"{rel}: {type(exc).__name__}")
            rep.added = len(files)
            rep = self._finalize(rep, fresh=True)
        rep.duration_ms = (time.time() - t0) * 1000
        return rep

    def full_rebuild(self) -> IndexReport:
        with index_lock(self.s.data_dir):
            return self._full_locked()

    def _diff_scan(self, current: dict[str, tuple[float, int]],
                   stored: dict) -> tuple[list[str], list[str], list[str]]:
        """对比工作区扫描结果与索引记录，返回 (added, modified, deleted)。"""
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
        return added, modified, deleted

    def _incremental_locked(self, current: dict[str, tuple[float, int]] | None = None,
                            changes: tuple[list[str], list[str], list[str]] | None = None
                            ) -> IndexReport:
        t0 = time.time()
        self._embed_failed = False
        self._embed_error = ""
        rep = IndexReport(mode="incremental")
        with self.store.batch():
            if current is None:
                current = self._scan()
            stored = self.store.file_rows()
            added, modified, deleted = changes if changes is not None else self._diff_scan(current, stored)

            for rel in deleted:
                self.store.delete_file_cascade(rel)
            for rel in modified:
                self.store.delete_file_cascade(rel)
            for rel in added + modified:
                try:
                    _, _, warning = self._index_file(rel)
                    if warning:
                        rep.warnings.append(f"{rel}: {warning}")
                except Exception as exc:  # noqa: BLE001
                    log.warning("增量索引文件失败 %s: %s", rel, exc)
                    rep.warnings.append(f"{rel}: {type(exc).__name__}")

            rep.added, rep.modified, rep.deleted = len(added), len(modified), len(deleted)
            rep = self._finalize(rep, fresh=False)
        rep.duration_ms = (time.time() - t0) * 1000
        return rep

    def incremental(self) -> IndexReport:
        with index_lock(self.s.data_dir):
            stamp = self.store.get_meta("build_signature")
            if stamp != self._build_signature():
                log.info("解析器或向量模型变化，增量升级为全量重建")
                rep = self._full_locked()
                rep.mode = "full"
                return rep
            return self._incremental_locked()

    def _verify_summary(self, *, files_ok: bool, changed: list[str], missing: list[str],
                        extra: list[str], source: str) -> dict:
        st = self.store.stats()
        vectors_ok = st["chunks"] == st["vectors"]
        vector_status = self.store.get_meta("vector_status", "") or ""
        degraded = vector_status == "unavailable"
        compatible = self.store.get_meta("build_signature") == self._build_signature()
        consistent = bool(files_ok and compatible and (vectors_ok or degraded))
        return {
            "consistent": consistent,
            "files_ok": files_ok,
            "vectors_ok": vectors_ok,
            "vector_status": vector_status,
            "compatible": compatible,
            "source": source,
            "index_version": self.store.get_meta("index_version"),
            "indexed_at": self.store.get_meta("indexed_at"),
            "changed": changed[:20], "missing": missing[:20], "deleted": extra[:20],
            "counts": st,
            "parser_backend": ",".join(f"{lang}={backend}" for lang, backend
                                       in sorted(parser_backends().items())),
            "embedder": self.embedder.signature,
        }

    def verify(self) -> dict:
        """index_version 一致性校验：扫描工作区并与索引记录对比。"""
        current = self._scan()
        stored = self.store.file_rows()
        missing, changed, extra = self._diff_scan(current, stored)
        return self._verify_summary(
            files_ok=not (changed or missing or extra),
            changed=changed, missing=missing, extra=extra, source="scan")

    def verify_from_meta(self) -> dict:
        """常驻索引服务心跳有效时的快速校验：文件一致性由服务周期增量负责。"""
        return self._verify_summary(files_ok=True, changed=[], missing=[],
                                    extra=[], source="service_watch")

    def ensure_index(self) -> IndexReport:
        """查询前的守卫：一次扫描完成校验与修复；索引一致时返回 noop 报告。"""
        with index_lock(self.s.data_dir):
            if self.store.get_meta("index_version") is None:
                return self._full_locked()
            current = self._scan()
            stored = self.store.file_rows()
            added, modified, deleted = self._diff_scan(current, stored)
            st = self.store.stats()
            vector_status = self.store.get_meta("vector_status", "") or ""
            vectors_ok = st["chunks"] == st["vectors"]
            compatible = self.store.get_meta("build_signature") == self._build_signature()
            if not compatible:
                log.info("解析器或向量模型变化，重建全量索引")
                return self._full_locked()
            if not (added or modified or deleted) and (vectors_ok or vector_status == "unavailable"):
                rep = IndexReport(mode="noop",
                                  index_version=self.store.get_meta("index_version") or "")
                rep.symbols = st["symbols"]
                rep.chunks = st["chunks"]
                rep.edges = st["edges"]
                rep.vectors = st["vectors"]
                rep.vector_status = vector_status
                rep.build_signature = self.store.get_meta("build_signature", "") or ""
                rep.backend = ",".join(f"{lang}={backend}" for lang, backend
                                       in sorted(parser_backends().items()))
                rep.embedder = self.embedder.signature
                return rep
            return self._incremental_locked(current=current, changes=(added, modified, deleted))
