from conftest import ROOT
from ragdemo.evaluate import evaluate, load_golden, sweep

GOLDEN = ROOT / "data" / "golden.jsonl"


def test_recupera_documento_certo(pipeline):
    hits = pipeline.retriever.search("Quantos caracteres precisa ter a senha?")
    assert hits[0].chunk.source == "seguranca-informacao.md"


def test_resposta_cita_trecho_recuperado(pipeline):
    a = pipeline.ask("Com que frequência tenho que trocar minha senha?")
    assert not a.refused and "180 dias" in a.text
    assert a.citations and not a.invalid_citations


def test_recusa_pergunta_fora_do_escopo(pipeline):
    a = pipeline.ask("Qual é o salário do CEO?")
    assert a.refused and not a.citations


def test_metricas_minimas(pipeline):
    # pisos abaixo do medido (hit@1 96%, hit@4 100%, mrr 98%) para absorver pequenas mudanças
    r = evaluate(pipeline, load_golden(GOLDEN))
    assert r["hit@4"] >= 0.95 and r["hit@1"] >= 0.90 and r["mrr"] >= 0.90
    assert r["resposta_correta"] >= 0.75 and r["citacao_valida"] >= 0.85
    assert r["recusa_indevida"] <= 0.15 and r["recusa_correta"] >= 0.50


def test_sweep_recusa_correta_cresce_com_o_limiar(pipeline):
    rows = sweep(pipeline, load_golden(GOLDEN), [0.0, 0.3, 0.9])
    assert [r["recusa_correta"] for r in rows] == sorted(r["recusa_correta"] for r in rows)
    assert rows[0]["recusa_indevida"] == 0 and rows[-1]["recusa_indevida"] == 1
