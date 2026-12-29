"""向量化：可插拔（离线确定性 hash / OpenAI 兼容接口）。

为什么有 hash embedder：项目必须在没有 API Key、没有网络的机器上跑通全链路，
否则"评测 harness 一键跑消融"永远只是纸面功能。hash embedder 不聪明，但确定性、可复现。

审计修复点：
1. 每个 embedder 都暴露 `signature`。索引版本和向量库都以它为准，
   换模型、换维度会触发重建，而不是把新旧向量混在一个矩阵里做点积。
2. OpenAI 客户端复用同一个 httpx.Client，避免每次调用重建连接池。
3. 配置要求 openai 但没有 Key 时明确告警，并降级到 hash。
4. `cosine_topk` 校验矩阵维度，形状不一致直接报出可定位的错误。
"""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from ..logging import get_logger
from ..textutil import tokenize

log = get_logger("repopilot.embed")


class Embedder(Protocol):
    dim: int
    name: str
    signature: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """特征哈希 + 词/字符 n-gram，L2 归一化。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"
        self.signature = self.name

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        for t in toks:
            h = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
            vec[h % self.dim] += 1.0
            # 字符 3-gram：缓解标识符拼写差异
            for i in range(len(t) - 2):
                g = t[i:i + 3]
                hg = int(hashlib.md5(g.encode()).hexdigest()[:8], 16)
                vec[hg % self.dim] += 0.3
        n = float(np.linalg.norm(vec))
        if n > 0:
            vec /= n
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._one(t) for t in texts])


class OpenAIEmbedder:
    """走 OpenAI 兼容的 /v1/embeddings。

    维度来源统一为配置的 `dim`：text-embedding-3 系列通过请求参数 `dimensions`
    请求该维度；其他模型要求配置值等于模型原生维度，响应维度与配置不符时直接报错，
    让配置错误在第一次调用就暴露。`signature` 在进程生命周期内保持不变。
    """

    def __init__(self, model: str, api_key: str, base_url: str | None = None,
                 batch: int = 64, dim: int = 1536) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.batch = max(1, min(int(batch), 256))
        self.name = model
        self.dim = max(1, int(dim))
        self._client = None

    @property
    def signature(self) -> str:
        return f"openai:{self.model}:{self.dim}"

    @property
    def _supports_dimensions(self) -> bool:
        return self.model.startswith("text-embedding-3")

    def _client_or_create(self):
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=60.0, follow_redirects=False)
        return self._client

    def _request_body(self, chunk: list[str]) -> dict:
        body: dict = {"model": self.model, "input": chunk}
        if self._supports_dimensions:
            body["dimensions"] = self.dim
        return body

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        client = self._client_or_create()
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i:i + self.batch]
            try:
                r = client.post(
                    f"{self.base_url}/embeddings",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=self._request_body(chunk),
                )
            except Exception as exc:  # noqa: BLE001 - 统一转成带上下文的可读错误
                raise RuntimeError(f"embedding 请求失败: {type(exc).__name__}") from exc
            if r.status_code >= 400:
                detail = r.text[:200].replace("\n", " ")
                raise RuntimeError(f"embedding 接口返回 {r.status_code}: {detail}")
            data = r.json().get("data")
            if not isinstance(data, list) or len(data) != len(chunk):
                raise RuntimeError(
                    f"embedding 返回条数不匹配: 期望 {len(chunk)}，实际 {len(data) if isinstance(data, list) else '非列表'}")
            out.extend(d["embedding"] for d in data)
        arr = np.array(out, dtype=np.float32)
        if arr.size and arr.ndim == 2 and arr.shape[0]:
            actual = int(arr.shape[1])
            if actual != self.dim:
                raise RuntimeError(
                    f"embedding 返回维度 {actual} 与 REPOPILOT_EMBED_DIM={self.dim} 不一致；"
                    f"把 REPOPILOT_EMBED_DIM 设为 {actual}，或换用支持 dimensions 参数的模型")
            arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)
        return arr

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


def get_embedder(provider: str, dim: int = 256, model: str = "", api_key: str | None = None,
                 base_url: str | None = None) -> Embedder:
    if provider == "openai":
        if api_key:
            return OpenAIEmbedder(model or "text-embedding-3-small", api_key, base_url, dim=dim)
        log.warning("REPOPILOT_EMBED_PROVIDER=openai 但未提供 API Key，降级为离线 hash 向量")
    return HashEmbedder(dim)


def cosine_topk(query: np.ndarray, ids: list[str], mat: np.ndarray, k: int) -> list[tuple[str, float]]:
    if mat.size == 0 or not ids:
        return []
    if mat.ndim != 2:
        raise ValueError(f"向量矩阵应为二维，实际 {mat.ndim} 维")
    if query.ndim != 1 or query.shape[0] != mat.shape[1]:
        raise ValueError(
            f"查询向量维度 {query.shape} 与库内向量维度 {mat.shape} 不一致，请重建索引")
    if len(ids) != mat.shape[0]:
        raise ValueError(f"chunk 数量 {len(ids)} 与向量行数 {mat.shape[0]} 不一致，索引损坏")
    sims = mat @ query
    k = max(1, min(int(k), len(ids)))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(ids[i], float(sims[i])) for i in idx]
