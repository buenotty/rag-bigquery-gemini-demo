"""Backends do Google testados com clientes simulados (nenhuma chamada de rede)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from ragdemo.corpus import Chunk
from ragdemo.embeddings import GeminiEmbedder
from ragdemo.generate import REFUSAL, GeminiGenerator
from ragdemo.retrieve import Hit
from ragdemo.store import BigQueryStore


class FakeModels:
    def __init__(self, text="resposta [a#1] e [x#9]"):
        self.calls, self.text = [], text

    def embed_content(self, model, contents, config):
        self.calls.append(("embed", model, list(contents), config))
        return NS(embeddings=[NS(values=[3.0, 4.0]) for _ in contents])

    def generate_content(self, model, contents, config):
        self.calls.append(("gen", model, contents, config))
        return NS(text=self.text)


def hit(cid="a#1"):
    return Hit(Chunk(cid, "a.md", "A", "A\ntexto"), 0.1, 0.9, 1.0)


def test_gemini_embedder_normaliza_em_lotes_e_usa_task_type():
    fake = NS(models=FakeModels())
    emb = GeminiEmbedder(client=fake, batch=2, dim=2)
    docs = emb.embed_documents(["a", "b", "c"])
    assert len(docs) == 3 and np.allclose(docs[0], [0.6, 0.8])
    calls = fake.models.calls
    assert [len(c[2]) for c in calls] == [2, 1]
    assert calls[0][3] == {"task_type": "RETRIEVAL_DOCUMENT", "output_dimensionality": 2}
    emb.embed_query("q")
    assert fake.models.calls[-1][3]["task_type"] == "RETRIEVAL_QUERY"


def test_gemini_generator_separa_citacoes_validas_e_invalidas():
    fake = NS(models=FakeModels())
    a = GeminiGenerator(client=fake).generate("pergunta", [hit()])
    assert a.citations == ["a#1"] and a.invalid_citations == ["x#9"] and not a.refused
    assert "NAO_ENCONTRADO" in fake.models.calls[0][3]["system_instruction"]
    assert "[a#1]" in fake.models.calls[0][2]


def test_gemini_generator_recusa_quando_modelo_diz_nao_encontrado():
    fake = NS(models=FakeModels(text="NAO_ENCONTRADO"))
    a = GeminiGenerator(client=fake).generate("pergunta", [hit()])
    assert a.refused and a.text == REFUSAL


class FakeBQ:
    def __init__(self):
        self.sql = self.config = None

    def query(self, sql, job_config):
        self.sql, self.config = sql, job_config
        rows = [{"id": "a#1", "source": "a.md", "heading": "A", "text": "A\nx", "distance": 0.25}]
        return NS(result=lambda: rows)


def test_bigquery_busca_vetorial_converte_distancia_em_similaridade():
    pytest.importorskip("google.cloud.bigquery")
    client = FakeBQ()
    store = BigQueryStore("proj.ds.chunks", client=client)
    ((chunk, sim),) = store.dense_search([0.1, 0.2], 5)
    assert chunk.id == "a#1" and sim == pytest.approx(0.75)
    assert "VECTOR_SEARCH(TABLE `proj.ds.chunks`" in client.sql and "top_k => 5" in client.sql
    param = client.config.query_parameters[0]
    assert param.name == "qvec" and list(param.values) == [0.1, 0.2]


def test_bigquery_rejeita_nome_de_tabela_invalido():
    with pytest.raises(ValueError):
        BigQueryStore("proj.ds.t`; x --", client=object())
