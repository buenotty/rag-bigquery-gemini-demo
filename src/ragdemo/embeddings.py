"""Embedders: um local (sem rede, para testes e CI) e um com a API do Gemini."""
import math
import zlib
from collections import Counter
from typing import Protocol

import numpy as np

from .text import tokens


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _unit(v) -> list[float]:
    a = np.asarray(v, dtype=float)
    n = np.linalg.norm(a)
    return (a / n if n else a).tolist()


class HashEmbedder:
    """TF-IDF com hashing de unigramas e bigramas. Baseline local, não entende paráfrase."""

    name = "hash-tfidf"

    def __init__(self, dim: int = 1024, idf: dict[str, float] | None = None):
        self.dim = dim
        self.idf = idf or {}

    @staticmethod
    def _features(text: str) -> list[str]:
        t = tokens(text)
        return t + [f"{a}_{b}" for a, b in zip(t, t[1:])]

    def fit(self, texts: list[str]) -> None:
        df: Counter = Counter()
        for t in texts:
            df.update(set(self._features(t)))
        n = len(texts)
        self.idf = {f: math.log((n + 1) / (c + 1)) + 1 for f, c in df.items()}

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim)
        for feat, count in Counter(self._features(text)).items():
            w = (1 + math.log(count)) * self.idf.get(feat, 1.0)
            h = zlib.crc32(feat.encode())
            v[h % self.dim] += w if (h >> 31) & 1 else -w
        return _unit(v)

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)

    def state(self) -> dict:
        return {"dim": self.dim, "idf": self.idf}

    @classmethod
    def from_state(cls, state: dict) -> "HashEmbedder":
        return cls(state["dim"], state["idf"])


class GeminiEmbedder:
    """Embeddings do Gemini via SDK google-genai (chave de API ou Vertex AI, pelas variáveis de ambiente do SDK)."""

    def __init__(self, client=None, model: str = "gemini-embedding-001", dim: int = 768, batch: int = 100):
        if client is None:
            from google import genai  # import tardio: o extra [gcp] só é exigido ao usar este backend

            client = genai.Client()
        self.client, self.model, self.dim, self.batch = client, model, dim, batch
        self.name = f"gemini:{model}:{dim}"

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            res = self.client.models.embed_content(
                model=self.model,
                contents=texts[i : i + self.batch],
                config={"task_type": task, "output_dimensionality": self.dim},
            )
            # com dimensão reduzida a API não normaliza os vetores
            out += [_unit(e.values) for e in res.embeddings]
        return out

    def embed_documents(self, texts):
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def state(self) -> dict:
        return {}
