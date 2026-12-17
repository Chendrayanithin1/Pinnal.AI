"""Local embeddings through Ollama's HTTP API (standard library only, fixed local URL).

nomic-embed-text is trained with task prefixes: documents are embedded as
"search_document: ..." and queries as "search_query: ...". Leaving the prefixes off
measurably hurts retrieval, so they are part of the interface, not an option.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], kind: str) -> np.ndarray: ...  # kind: "document" | "query"


@dataclass
class OllamaEmbedder:
    model: str = "nomic-embed-text"
    host: str = "http://127.0.0.1:11434"
    timeout_s: float = 120.0
    batch: int = 16

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        prefix = {"document": "search_document: ", "query": "search_query: "}[kind]
        rows = []
        for i in range(0, len(texts), self.batch):
            body = json.dumps({"model": self.model, "input": [prefix + t for t in texts[i:i + self.batch]]}).encode()
            req = urllib.request.Request(f"{self.host}/api/embed", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # noqa: S310 (fixed local URL)
                rows.extend(json.loads(r.read())["embeddings"])
        return normalize(np.asarray(rows, dtype=np.float32))

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=3) as r:  # noqa: S310
                names = {m["name"].split(":")[0] for m in json.loads(r.read()).get("models", [])}
            return self.model.split(":")[0] in names
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            return False


@dataclass
class HashEmbedder:
    """Deterministic bag-of-words test double: no model, no network. Shared words give
    a positive cosine, which is all the index tests need."""

    dims: int = 256
    name: str = "hash"

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        from .index import tokenize

        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dims] += 1.0
        return normalize(out)


def normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)
