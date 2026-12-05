"""向量化：可插拔（离线确定性 hash / OpenAI 兼容接口）。

为什么要一个 hash embedder：项目必须在没有 API Key、没有网络的机器上跑通全链路，
否则"评测 harness 一键跑消融"永远只是纸面功能。hash embedder 不聪明，但确定性、可复现。
"""
from __future__ import annotations

import hashlib
import math
from typing import Protocol

import numpy as np

from ..textutil import tokenize


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """特征哈希 + 词/字符 n-gram，L2 归一化。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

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
    """走 OpenAI 兼容的 /v1/embeddings。"""

    def __init__(self, model: str, api_key: str, base_url: str | None = None, batch: int = 64) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.batch = batch
        self.name = model
        self.dim = 1536

    def embed(self, texts: list[str]) -> np.ndarray:
        import httpx

        out: list[list[float]] = []
        with httpx.Client(timeout=60) as client:
            for i in range(0, len(texts), self.batch):
                chunk = texts[i:i + self.batch]
                r = client.post(
                    f"{self.base_url}/embeddings",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "input": chunk},
                )
                r.raise_for_status()
                out.extend(d["embedding"] for d in r.json()["data"])
        arr = np.array(out, dtype=np.float32)
        if arr.size and arr.shape[0]:
            self.dim = arr.shape[1]
            arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)
        return arr


def get_embedder(provider: str, dim: int = 256, model: str = "", api_key: str | None = None,
                 base_url: str | None = None) -> Embedder:
    if provider == "openai" and api_key:
        return OpenAIEmbedder(model or "text-embedding-3-small", api_key, base_url)
    return HashEmbedder(dim)


def cosine_topk(query: np.ndarray, ids: list[str], mat: np.ndarray, k: int) -> list[tuple[str, float]]:
    if mat.size == 0 or not ids:
        return []
    sims = mat @ query
    k = min(k, len(ids))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(ids[i], float(sims[i])) for i in idx]
