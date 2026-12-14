"""Avaliação contra gabarito: recuperação, resposta, citações e recusa."""
import json
from pathlib import Path

from .pipeline import Pipeline
from .text import normalize


def load_golden(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _rate(n: int, d: int) -> float:
    return n / d if d else 0.0


def evaluate(pipeline: Pipeline, golden: list[dict]) -> dict:
    ans = [g for g in golden if g["answerable"]]
    out_of_scope = [g for g in golden if not g["answerable"]]
    hit1 = hitk = answered_ok = cite_ok = false_refusal = 0
    mrr = 0.0
    failures = []
    for g in ans:
        a = pipeline.ask(g["q"])
        sources = [h.chunk.source for h in a.hits]
        if sources[:1] == [g["source"]]:
            hit1 += 1
        if g["source"] in sources:
            hitk += 1
            mrr += 1 / (sources.index(g["source"]) + 1)
        if a.refused:
            false_refusal += 1
            failures.append((g["q"], "recusou"))
            continue
        text = normalize(a.text)
        ok = all(normalize(m) in text for m in g["must_include"])
        answered_ok += ok
        cited = {h.chunk.source for h in a.hits if h.chunk.id in a.citations}
        cite_ok += g["source"] in cited and not a.invalid_citations
        if not ok:
            failures.append((g["q"], "resposta sem o trecho esperado"))
    correct_refusal = sum(pipeline.ask(g["q"]).refused for g in out_of_scope)
    n = len(ans)
    return {
        "perguntas_com_resposta": n,
        "perguntas_fora_do_escopo": len(out_of_scope),
        "hit@1": _rate(hit1, n),
        f"hit@{pipeline.retriever.k}": _rate(hitk, n),
        "mrr": _rate(mrr, n),
        "resposta_correta": _rate(answered_ok, n),
        "citacao_valida": _rate(cite_ok, n),
        "recusa_indevida": _rate(false_refusal, n),
        "recusa_correta": _rate(correct_refusal, len(out_of_scope)),
        "falhas": failures,
    }


def sweep(pipeline: Pipeline, golden: list[dict], thresholds: list[float]) -> list[dict]:
    """Só recuperação + portão (sem gerar texto): como o limiar troca recusa indevida por recusa correta."""
    best = {g["q"]: max((h.dense for h in pipeline.retriever.search(g["q"])), default=0.0) for g in golden}
    rows = []
    for t in thresholds:
        ans = [g for g in golden if g["answerable"]]
        oos = [g for g in golden if not g["answerable"]]
        rows.append(
            {
                "min_score": t,
                "recusa_indevida": _rate(sum(best[g["q"]] < t for g in ans), len(ans)),
                "recusa_correta": _rate(sum(best[g["q"]] < t for g in oos), len(oos)),
            }
        )
    return rows
