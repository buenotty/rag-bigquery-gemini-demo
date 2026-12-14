"""Armazenamento de vetores: em memória (arquivo JSON) ou no BigQuery (VECTOR_SEARCH)."""
import json
import re
from pathlib import Path
from typing import Protocol

import numpy as np

from .corpus import Chunk


class Store(Protocol):
    def all_chunks(self) -> list[Chunk]: ...
    def dense_search(self, qvec: list[float], n: int) -> list[tuple[Chunk, float]]: ...


class MemoryStore:
    def __init__(self, chunks: list[Chunk], vectors: list[list[float]]):
        self.chunks = chunks
        self.matrix = np.asarray(vectors, dtype=float)

    def all_chunks(self):
        return self.chunks

    def dense_search(self, qvec, n):
        sims = self.matrix @ np.asarray(qvec, dtype=float)
        order = np.argsort(-sims)[:n]
        return [(self.chunks[i], float(sims[i])) for i in order]

    def save(self, path: str | Path, embedder_name: str, embedder_state: dict) -> None:
        rows = [{**c.__dict__, "vector": v} for c, v in zip(self.chunks, self.matrix.tolist())]
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"embedder": embedder_name, "state": embedder_state, "chunks": rows}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> tuple["MemoryStore", str, dict]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        chunks = [Chunk(r["id"], r["source"], r["heading"], r["text"]) for r in data["chunks"]]
        return cls(chunks, [r["vector"] for r in data["chunks"]]), data["embedder"], data["state"]


_TABLE = re.compile(r"^[\w-]+\.[\w-]+\.[\w-]+$")


class BigQueryStore:
    """Experimental: escrito conforme a documentação de VECTOR_SEARCH e testado só com cliente simulado."""

    def __init__(self, table: str, client=None):
        if not _TABLE.match(table):
            raise ValueError("use projeto.dataset.tabela")
        if client is None:
            from google.cloud import bigquery

            client = bigquery.Client()
        self.table, self.client = table, client

    def ingest(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        from google.cloud import bigquery

        schema = [
            bigquery.SchemaField("id", "STRING"),
            bigquery.SchemaField("source", "STRING"),
            bigquery.SchemaField("heading", "STRING"),
            bigquery.SchemaField("text", "STRING"),
            bigquery.SchemaField("embedding", "FLOAT64", mode="REPEATED"),
        ]
        rows = [{**c.__dict__, "embedding": v} for c, v in zip(chunks, vectors)]
        job = self.client.load_table_from_json(
            rows, self.table, job_config=bigquery.LoadJobConfig(schema=schema, write_disposition="WRITE_TRUNCATE")
        )
        job.result()

    def _query(self, sql: str, params=None):
        from google.cloud import bigquery

        cfg = bigquery.QueryJobConfig(query_parameters=params or [])
        return list(self.client.query(sql, job_config=cfg).result())

    def all_chunks(self):
        rows = self._query(f"SELECT id, source, heading, text FROM `{self.table}` ORDER BY id")
        return [Chunk(r["id"], r["source"], r["heading"], r["text"]) for r in rows]

    def dense_search(self, qvec, n):
        from google.cloud import bigquery

        sql = (
            "SELECT base.id AS id, base.source AS source, base.heading AS heading, base.text AS text, distance "
            f"FROM VECTOR_SEARCH(TABLE `{self.table}`, 'embedding', (SELECT @qvec AS embedding), "
            f"top_k => {int(n)}, distance_type => 'COSINE') ORDER BY distance"
        )
        rows = self._query(sql, [bigquery.ArrayQueryParameter("qvec", "FLOAT64", qvec)])
        # distância cosseno do BigQuery = 1 - similaridade
        return [(Chunk(r["id"], r["source"], r["heading"], r["text"]), 1.0 - r["distance"]) for r in rows]
