"""Pergunta → busca → portão de evidência → resposta."""
from .generate import REFUSAL, Answer
from .retrieve import Retriever


class Pipeline:
    def __init__(self, retriever: Retriever, generator, min_score: float):
        self.retriever, self.generator, self.min_score = retriever, generator, min_score

    def ask(self, question: str) -> Answer:
        hits = self.retriever.search(question)
        # portão: sem trecho com similaridade suficiente, recusa em vez de deixar o modelo inventar
        if not hits or max(h.dense for h in hits) < self.min_score:
            return Answer(REFUSAL, refused=True, hits=hits)
        return self.generator.generate(question, hits)
