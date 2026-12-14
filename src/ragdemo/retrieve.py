"""Busca híbrida: BM25 (lexical) + vetores (denso), combinados por Reciprocal Rank Fusion."""
import math
from collections import Counter
from dataclasses import dataclass

from .corpus import Chunk
from .store import Store
from .text import tokens


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avg = sum(map(len, docs)) / max(len(docs), 1)
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for t in query:
                if t in tf:
                    s += self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # pontuação RRF
    dense: float  # similaridade cosseno (0 se não veio na busca densa)
    lexical: float  # pontuação BM25


class Retriever:
    def __init__(self, store: Store, embedder, k: int = 4, pool: int = 20, rrf_k: int = 60):
        self.store, self.embedder, self.k, self.pool, self.rrf_k = store, embedder, k, pool, rrf_k
        self.chunks = store.all_chunks()
        self.bm25 = BM25([tokens(c.text) for c in self.chunks])

    def search(self, question: str) -> list[Hit]:
        lex_scores = self.bm25.scores(tokens(question))
        lex_rank = [i for i in sorted(range(len(self.chunks)), key=lambda i: -lex_scores[i]) if lex_scores[i] > 0][: self.pool]
        dense = self.store.dense_search(self.embedder.embed_query(question), self.pool)
        index = {c.id: i for i, c in enumerate(self.chunks)}

        fused: dict[str, float] = {}
        for rank, i in enumerate(lex_rank):
            fused[self.chunks[i].id] = fused.get(self.chunks[i].id, 0) + 1 / (self.rrf_k + rank + 1)
        for rank, (c, _) in enumerate(dense):
            fused[c.id] = fused.get(c.id, 0) + 1 / (self.rrf_k + rank + 1)

        cos = {c.id: s for c, s in dense}
        top = sorted(fused, key=lambda cid: -fused[cid])[: self.k]
        return [Hit(self.chunks[index[cid]], fused[cid], cos.get(cid, 0.0), lex_scores[index[cid]]) for cid in top]
