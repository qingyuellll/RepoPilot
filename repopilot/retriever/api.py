"""检索总入口：四路召回 → RRF → 启发式重排 → 预算打包。

所有可选开关都用参数表达（routes / rerank / llm），
这样 eval/ablations.py 只需要改参数组合，不需要改代码路径——
消融实验的前提是同一条代码路径、只换开关。

审计修复点：
1. `rerank` 真正贯穿 search/locate/context，三处不再各自写死默认值。
2. 测试文件判定统一使用 `pathutil.is_test_path`，不再用 `"/test" in file` 这种误判。
3. 向量路失败时记录错误并让本路返回空，其余三路继续工作。
4. 图种子从符号命中批量取 chunk，不再逐条查询。
"""
from __future__ import annotations

import threading
import time

from ..config import Settings
from ..indexer.builder import IndexBuilder
from ..indexer.embed import Embedder, get_embedder
from ..indexer.graph import CodeGraph, get_graph
from ..indexer.store import Store
from ..logging import get_logger
from ..pathutil import is_source_file, is_test_path
from .base import Evidence, FileHit
from .bm25 import BM25Index
from .fusion import coverage_bonus, rrf
from .graph_route import GraphRoute
from .packer import ContextPacker
from .rerank import heuristic_rerank, llm_rerank, wants_test_change
from .symbol_route import SymbolRoute
from .vector import VectorIndex

DEFAULT_ROUTES = ("symbol", "bm25", "vector", "graph")
log = get_logger("repopilot.retriever")


class Retriever:
    def __init__(self, settings: Settings, store: Store | None = None,
                 embedder: Embedder | None = None, graph: CodeGraph | None = None,
                 tracer=None) -> None:
        self.s = settings
        self.store = store or Store(settings.db_path)
        self.embedder = embedder or get_embedder(
            settings.embed_provider, settings.embed_dim, settings.embed_model,
            settings.llm_api_key, settings.llm_base_url)
        self.graph = graph or get_graph(self.store, settings)
        self.symbol_route = SymbolRoute(self.store)
        self.graph_route = GraphRoute(self.store, self.graph)
        self.vector_index = VectorIndex(self.store, self.embedder)
        self.packer = ContextPacker(self.store, settings.map_token_budget, settings.pack_token_budget)
        self._bm25: BM25Index | None = None
        self._bm25_version = ""
        self._build_lock = threading.Lock()
        self.tracer = tracer
        self.vector_error = ""

    # ---------------- 懒加载 ----------------
    def _bm25_index(self) -> BM25Index:
        version = self.store.get_meta("index_version", "") or ""
        if self._bm25 is None or version != self._bm25_version:
            with self._build_lock:                     # 双检：并发 run 只建一次 BM25
                if self._bm25 is None or version != self._bm25_version:
                    t0 = time.time()
                    docs = [(r["id"], f"{r['file']}\n{r['symbol_id']}\n{r['text']}")
                            for r in self.store.all_chunks()]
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

        if "symbol" in routes:
            out["symbol"] = self.symbol_route.search(query, k=k_each)

        if "bm25" in routes:
            out["bm25"] = [(c, s, "BM25 文本命中") for c, s in self._bm25_index().search(query, k=k_each)]

        if "vector" in routes:
            try:
                out["vector"] = [(c, s, "向量语义命中")
                                 for c, s in self.vector_index.search(query, k=k_each)]
            except Exception as exc:  # noqa: BLE001 - 单路失败降级，不拖垮检索
                self.vector_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                log.warning("向量召回失败，本次跳过该路: %s", self.vector_error)
                out["vector"] = []

        if "graph" in routes:
            # 种子只从最精确的一路取。把弱向量召回当种子，图扩展会沿公共边扩散到全仓。
            seeds: list[str] = []
            top_symbols = out.get("symbol", [])[:4]
            if top_symbols:
                rows = self.store.chunks_by_ids([cid for cid, _s, _r in top_symbols])
                for cid, _s, _r in top_symbols:
                    row = rows.get(cid)
                    if row:
                        seeds.append(row["symbol_id"])
            seeds = list(dict.fromkeys(seeds))
            out["graph"] = self.graph_route.search(seeds, k=k_each)
        return out

    # ---------------- 搜索 ----------------
    def search(self, query: str, k: int = 12, routes: tuple[str, ...] = DEFAULT_ROUTES,
               rerank: bool = True, llm=None) -> list[Evidence]:
        if k <= 0:
            return []
        cands = self.candidates(query, routes=routes)
        fused = rrf({r: [(c, s) for c, s, _ in v] for r, v in cands.items() if v})
        if not fused:
            return []

        reasons: dict[str, str] = {}
        for _route, items in cands.items():
            for cid, _s, why in items:
                if why:
                    reasons.setdefault(cid, why)

        rows = self.store.chunks_by_ids([c for c, _, _ in fused[: max(k * 4, 40)]])
        labels = self.store.symbol_labels([r["symbol_id"] for r in rows.values()])
        seed_files = {r["file"] for r in rows.values() if is_source_file(r["file"])}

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
                    ev, query, rrf_score, seed_files, is_test_file=is_test_path(row["file"]),
                )
                ev.score += coverage_bonus(hit_routes)
                ev.reason = "; ".join(filter(None, [ev.reason, *why]))
            evs.append(ev)

        evs.sort(key=lambda e: -e.score)
        if llm is not None:
            evs = llm_rerank(query, evs[: max(k * 2, 16)], llm, top_n=k)
        return evs[:k]

    # ---------------- 文件级定位 ----------------
    def files_from_evidence(self, evs: list[Evidence], query: str,
                            top_files: int = 5) -> list[FileHit]:
        """把已召回的 Evidence 聚合为文件级候选，不再重复跑一次检索。"""
        wants_test = wants_test_change(query)
        agg: dict[str, FileHit] = {}
        for e in evs:
            is_test = is_test_path(e.file)
            weight = 1.0 if (wants_test or not is_test) else 0.55
            hit = agg.get(e.file)
            if hit is None:
                agg[e.file] = FileHit(file=e.file, score=e.score * weight,
                                      routes=list(e.extra.get("routes", [])), symbols=[e.label],
                                      tokens=int(e.tokens * weight))
            else:
                hit.score += e.score * 0.5 * weight       # 同文件多条命中累加，但不线性放大
                hit.symbols.append(e.label)
                hit.routes += e.extra.get("routes", [])
                hit.tokens += int(e.tokens * weight)
        files = sorted(agg.values(), key=lambda h: -h.score)[:max(0, top_files)]
        for f in files:
            f.routes = list(dict.fromkeys(f.routes))
            f.symbols = list(dict.fromkeys(f.symbols))
        return files

    def locate(self, query: str, top_files: int = 5, routes: tuple[str, ...] = DEFAULT_ROUTES,
               rerank: bool = True, llm=None) -> list[FileHit]:
        """文件级定位。

        测试文件默认作为上下文而不是改动目标：失败测试告诉你期望什么，
        通常不是要改的那个文件。用户明确要求改测试时才改变权重。
        """
        evs = self.search(query, k=24, routes=routes, rerank=rerank, llm=llm)
        return self.files_from_evidence(evs, query, top_files=top_files)

    # ---------------- 上下文 ----------------
    def context_from_evidence(self, evs: list[Evidence],
                              budget: int | None = None) -> tuple[str, list[Evidence]]:
        files = list(dict.fromkeys(e.file for e in evs))[:6]
        map_block = self.packer.render_map_block(files)
        body, used = self.packer.pack(evs, budget)
        text = f"{map_block}\n\n<body>\n{body}\n</body>" if map_block else f"<body>\n{body}\n</body>"
        return text, used

    def context(self, query: str, budget: int | None = None, k: int = 12,
                routes: tuple[str, ...] = DEFAULT_ROUTES, rerank: bool = True,
                llm=None) -> tuple[str, list[Evidence]]:
        evs = self.search(query, k=k, routes=routes, rerank=rerank, llm=llm)
        return self.context_from_evidence(evs, budget)
