from pathlib import Path

import pytest

from ragdemo.corpus import load_chunks
from ragdemo.embeddings import HashEmbedder
from ragdemo.generate import ExtractiveGenerator
from ragdemo.pipeline import Pipeline
from ragdemo.retrieve import Retriever
from ragdemo.store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def pipeline():
    chunks = load_chunks(ROOT / "data" / "docs")
    emb = HashEmbedder()
    emb.fit([c.text for c in chunks])
    store = MemoryStore(chunks, emb.embed_documents([c.text for c in chunks]))
    return Pipeline(Retriever(store, emb, k=4), ExtractiveGenerator(), min_score=0.15)
