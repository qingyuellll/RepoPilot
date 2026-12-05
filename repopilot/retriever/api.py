"""检索总入口：四路召回 → RRF → 启发式重排 → 预算打包。

所有可选开关都用"参数"表达（routes / rerank / llm），
这样 eval/ablations.py 只需要改参数组合，不需要改代码路径——
消融实验的前提是"同一条代码路径、只换开关"。
"""
from __future__ import annotations

import threading
import time

from ..config import Settings
from ..indexer.builder import IndexBuilder
from ..indexer.embed import Embedder, get_embedder
from ..indexer.graph import CodeGraph, get_graph
from ..indexer.store import Store
from .base import Evidence, FileHit
from .bm25 import BM25Index
from .fusion import coverage_bonus, rrf
from .graph_route import GraphRoute
from .packer import ContextPacker
from .rerank import heuristic_rerank, llm_rerank
from .symbol_route import SymbolRoute
from .vector import VectorIndex

DEFAULT_ROUTES = ("symbol", "bm25", "vector", "graph")


class Retriever:
    def __init__(self, settings: Settings, store: Store | None = None,
                 embedder: Embedder | None = None, graph: CodeGraph | None = None,
                 tracer=None) -> None:
        self.s = settings
        self.store = store or Store(settings.db_path)
        self.embedder = embedder or get_embedder(
            settings.embed_provider, settings.embed_dim, settings.embed_model,
            settings.llm_api_key, settings.llm_base_url)
        self.graph = graph or get_graph(self.store)
        self.symbol_route = SymbolRoute(self.store)
        self.graph_route = GraphRoute(self.store, self.graph)
        self.vector_index = VectorIndex(self.store, self.embedder)
        self.packer = ContextPacker(self.store, settings.map_token_budget, settings.pack_token_budget)
        self._bm25: BM25Index | None = None
        self._bm25_version = ""
        self._build_lock = threading.Lock()
        self.tracer = tracer

    # ---------------- 懒加载 ----------------
    def _bm25_index(self) -> BM25Index:
        version = self.store.get_meta("index_version", "") or ""
        if self._bm25 is None or version != self._bm25_version:
            with self._build_lock:                     # 双检：并发 run 只建一次 BM25
                if self._bm25 is None or version != self._bm25_version:
                    t0 = time.time()
                    docs = [(r["id"], f"{r['file']}\n{r['symbol_id']}\n{r['text']}") for r in self.store.all_chunks()]
                    self._bm25 = BM25Index(docs)
                    self._bm25_version = version
                    if self.tracer:
                        with self.tracer.span("retriever.bm25_build", docs=len(docs),
                                              duration_hint_ms=round((time.time() - t0) * 1000, 1)):
                            pass
        return self._bm25

    def ensure_index(self):
        return IndexBuilder(self.s, self.store, self.embedder).ensure_index()

    # ---------------- 候选 ----------------
    def candidates(self, query: str, routes: tuple[str, ...] = DEFAULT_ROUTES,
                   k_each: int = 20) -> dict[str, list[tuple[str, float, str]]]:
        out: dict[str, list[tuple[str, float, str]]] = {}

        sym_hits: list[tuple[str, float, str]] = []
        if "symbol" in routes:
            sym_hits = self.symbol_route.search(query, k=k_each)
            out["symbol"] = [(c, s, r) for c, s, r in sym_hits]

        if "bm25" in routes:
            out["bm25"] = [(c, s, "BM25 文本命中") for c, s in self._bm25_index().search(query, k=k_each)]

        if "vector" in routes:
            out["vector"] = [(c, s, "向量语义命中") for c, s in self.vector_index.search(query, k=k_each)]

        if "graph" in routes:
            # 种子只从**最精确**的一路取。踩过的坑：把弱向量召回也当种子，
            # 图扩展会沿"clamp 被 6 个模块调用"这种公共边扩散，把整个仓库拖进来。
            seed_symbols: list[str] = []
            # 只认符号路：图导航必须有"精确锚点"，用弱向量当种子会沿公共边扩散到全仓
            for cid, _s, _r in out.get("symbol", [])[:4]:
                row = self.store.chunks_by_ids([cid]).get(cid)
                if row:
                    seed_symbols.append(row["symbol_id"])
            seed_symbols = list(dict.fromkeys(seed_symbols))
            out["graph"] = self.graph_route.search(seed_symbols, k=k_each)
        return out

    # ---------------- 搜索 ----------------
    def search(self, query: str, k: int = 12, routes: tuple[str, ...] = DEFAULT_ROUTES,
               rerank: bool = True, llm=None) -> list[Evidence]:
        cands = self.candidates(query, routes=routes)
        fused = rrf({r: [(c, s) for c, s, _ in v] for r, v in cands.items() if v})
        if not fused:
            return []

        reasons: dict[str, str] = {}
        for route, items in cands.items():
            for cid, _s, why in items:
                if why:
                    reasons.setdefault(cid, why)

        rows = self.store.chunks_by_ids([c for c, _, _ in fused[: max(k * 4, 40)]])
        labels = self.store.symbol_labels([r["symbol_id"] for r in rows.values()])
        seed_files = {r["file"] for r in rows.values() if r["file"].endswith(".py")}

        evs: list[Evidence] = []
        for cid, rrf_score, hit_routes in fused:
            row = rows.get(cid)
            if row is None:
                continue
            ev = Evidence(
                chunk_id=cid, symbol_id=row["symbol_id"], file=row["file"],
                start=row["start"], end=row["end"], label=labels.get(row["symbol_id"], row["symbol_id"]),
                route="+".join(hit_routes), score=rrf_score, reason=reasons.get(cid, ""),
                text=row["text"], tokens=row["tokens"] or 0,
                extra={"routes": hit_routes},
            )
            if rerank:
                ev.score, why = heuristic_rerank(
                    ev, query, rrf_score, seed_files,
                    is_test_file=row["file"].split("/")[-1].startswith("test_") or "/test" in row["file"],
                )
                ev.score += coverage_bonus(hit_routes)
                ev.reason = "; ".join(filter(None, [ev.reason, *why]))
            evs.append(ev)

        evs.sort(key=lambda e: -e.score)
        if llm is not None:
            evs = llm_rerank(query, evs[: max(k * 2, 16)], llm, top_n=k)
        return evs[:k]

    # ---------------- 文件级定位 ----------------
    def locate(self, query: str, top_files: int = 5, routes: tuple[str, ...] = DEFAULT_ROUTES) -> list[FileHit]:
        """文件级定位。

        测试文件默认**降级为上下文**而不是改动目标：失败测试告诉你"期望什么"，
        但不该是你要改的那个文件。除非用户明确要求改测试。
        """
        evs = self.search(query, k=24, routes=routes)
        from .rerank import _TEST_HINT

        wants_test_change = bool(_TEST_HINT.search(query))
        agg: dict[str, FileHit] = {}
        for e in evs:
            name = e.file.rsplit("/", 1)[-1]
            is_test = name.startswith("test_") or name.endswith("_test.py") or "/tests/" in f"/{e.file}"
            weight = 1.0 if (wants_test_change or not is_test) else 0.55
            hit = agg.get(e.file)
            if hit is None:
                agg[e.file] = FileHit(file=e.file, score=e.score * weight,
                                      routes=list(e.extra.get("routes", [])), symbols=[e.label])
            else:
                hit.score += e.score * 0.5 * weight       # 同文件多条命中累加，但不线性放大
                hit.symbols.append(e.label)
                hit.routes += e.extra.get("routes", [])
        files = sorted(agg.values(), key=lambda h: -h.score)[:top_files]
        for f in files:
            f.routes = list(dict.fromkeys(f.routes))
            f.symbols = list(dict.fromkeys(f.symbols))
        return files

    # ---------------- 上下文 ----------------
    def context(self, query: str, budget: int | None = None, k: int = 12,
                routes: tuple[str, ...] = DEFAULT_ROUTES) -> tuple[str, list[Evidence]]:
        evs = self.search(query, k=k, routes=routes)
        files = list(dict.fromkeys(e.file for e in evs))[:6]
        map_block = self.packer.render_map_block(files)
        body, used = self.packer.pack(evs, budget)
        text = f"{map_block}\n\n<body>\n{body}\n</body>" if map_block else f"<body>\n{body}\n</body>"
        return text, used
