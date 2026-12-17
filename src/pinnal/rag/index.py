"""Hybrid retrieval over corpus chunks.

Two rankers, because they fail differently on this corpus:
- BM25 (lexical). Parameter questions are full of exact tokens ("wale", "1x1 rib", "10%",
  "g/m2") and numbers. Embeddings blur those; BM25 matches them exactly.
- Cosine over nomic-embed-text vectors (semantic). Finds "load to extend" for a query
  about "tensile stiffness" when no word is shared.
They are fused by reciprocal rank fusion, score = sum_r 1 / (k + rank_r) with k = 60
(Cormack et al., SIGIR 2009). RRF uses only ranks, so the two incomparable score scales
never have to be calibrated against each other.

If Ollama is down at query time the search falls back to BM25 alone and says so.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import CHUNKS, INDEX_DIR, Chunk, load_chunks
from .embed import Embedder

EMBEDDINGS = INDEX_DIR / "embeddings.npy"
META = INDEX_DIR / "meta.json"
RRF_K = 60
_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[a-z]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [t.lower().replace(",", ".") for t in _TOKEN.findall(text)]


class BM25:
    """Okapi BM25 with the usual k1 = 1.5, b = 0.75."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(tok for t in self.tf for tok in t)
        n = len(docs)
        self.idf = {tok: math.log(1 + (n - c + 0.5) / (c + 0.5)) for tok, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for tok in set(tokenize(query)):
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(tok, 0)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score
    bm25_rank: int | None
    dense_rank: int | None


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray | None = None, embedder: Embedder | None = None):
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.bm25 = BM25([c.text for c in chunks])
        self.vectors = vectors
        self.embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "Index":
        return cls(chunks, embedder.embed([c.text for c in chunks], "document"), embedder)

    def save(self, directory: Path = INDEX_DIR) -> None:
        from .corpus import save_chunks

        directory.mkdir(parents=True, exist_ok=True)
        save_chunks(self.chunks, directory / CHUNKS.name)
        if self.vectors is not None:
            np.save(directory / EMBEDDINGS.name, self.vectors)
        (directory / META.name).write_text(json.dumps({
            "embedder": getattr(self.embedder, "name", None), "chunks": len(self.chunks),
            "dims": None if self.vectors is None else int(self.vectors.shape[1])}, indent=1))

    @classmethod
    def load(cls, directory: Path = INDEX_DIR, embedder: Embedder | None = None) -> "Index":
        chunks = load_chunks(directory / CHUNKS.name)
        vec_path = directory / EMBEDDINGS.name
        vectors = np.load(vec_path, allow_pickle=False) if vec_path.exists() else None
        if vectors is not None and len(vectors) != len(chunks):
            raise ValueError("embeddings and chunks are out of step; rebuild the index")
        return cls(chunks, vectors, embedder)

    def search(self, query: str, k: int = 5) -> tuple[list[Hit], str]:
        """Top-k chunks and the mode used ("hybrid" or "bm25")."""
        if not self.chunks:
            return [], "empty"
        bm = self.bm25.scores(query)
        rankings = {"bm25": [i for i in np.argsort(-bm) if bm[i] > 0]}
        mode = "bm25"
        if self.vectors is not None and self.embedder is not None:
            try:
                q = self.embedder.embed([query], "query")[0]
                dense = self.vectors @ q
                rankings["dense"] = list(np.argsort(-dense))
                mode = "hybrid"
            except OSError:  # Ollama down (URLError is an OSError): degrade, don't fail
                pass
        fused: dict[int, float] = {}
        ranks: dict[str, dict[int, int]] = {}
        for name, order in rankings.items():
            ranks[name] = {int(i): r for r, i in enumerate(order)}
            for r, i in enumerate(order):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
        top = sorted(fused, key=lambda i: (-fused[i], self.chunks[i].id))[:k]
        return [Hit(self.chunks[i], fused[i], ranks["bm25"].get(i), ranks.get("dense", {}).get(i)) for i in top], mode
