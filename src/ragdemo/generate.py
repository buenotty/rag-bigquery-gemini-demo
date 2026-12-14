"""Geração da resposta com citações: extrativa (local) ou Gemini."""
import re
from dataclasses import dataclass, field

from .retrieve import Hit
from .text import tokens

REFUSAL = "Não encontrei isso nos documentos."
NOT_FOUND = "NAO_ENCONTRADO"

SYSTEM = (
    "Você responde perguntas de colaboradores usando SOMENTE os trechos fornecidos. "
    "Cite o id do trecho entre colchetes depois de cada afirmação, por exemplo [reembolso-despesas#1]. "
    f"Se os trechos não trazem a resposta, responda exatamente {NOT_FOUND}. Não use conhecimento externo."
)


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    refused: bool = False
    hits: list[Hit] = field(default_factory=list)


def parse_citations(text: str, hits: list[Hit]) -> tuple[list[str], list[str]]:
    valid_ids = {h.chunk.id for h in hits}
    found = list(dict.fromkeys(re.findall(r"\[([^\[\]]+)\]", text)))
    return [c for c in found if c in valid_ids], [c for c in found if c not in valid_ids]


class ExtractiveGenerator:
    """Sem LLM: devolve as frases dos melhores trechos com mais termos em comum com a pergunta."""

    def generate(self, question: str, hits: list[Hit]) -> Answer:
        q = set(tokens(question))
        scored = []
        for rank, h in enumerate(hits[:3]):
            body = h.chunk.text.split("\n", 1)[-1]
            for s in re.split(r"(?<=[.!?])\s+", body):
                scored.append((len(q & set(tokens(s))), -rank, s, h.chunk.id))
        best = sorted(scored, key=lambda x: (-x[0], -x[1]))[:2]
        text = " ".join(f"{s} [{cid}]" for _, _, s, cid in best)
        cites, invalid = parse_citations(text, hits)
        return Answer(text, cites, invalid, False, hits)


class GeminiGenerator:
    def __init__(self, client=None, model: str = "gemini-2.5-flash"):
        if client is None:
            from google import genai

            client = genai.Client()
        self.client, self.model = client, model

    def generate(self, question: str, hits: list[Hit]) -> Answer:
        context = "\n\n".join(f"[{h.chunk.id}]\n{h.chunk.text}" for h in hits)
        prompt = f"Trechos:\n{context}\n\nPergunta: {question}"
        resp = self.client.models.generate_content(
            model=self.model, contents=prompt, config={"system_instruction": SYSTEM, "temperature": 0.0}
        )
        text = (resp.text or "").strip()
        if NOT_FOUND in text:
            return Answer(REFUSAL, [], [], True, hits)
        cites, invalid = parse_citations(text, hits)
        return Answer(text, cites, invalid, False, hits)
