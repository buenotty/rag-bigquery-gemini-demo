"""Leitura dos documentos Markdown e divisão em trechos (chunks) por seção."""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading: str
    text: str


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    out, cur = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        if cur and len(cur) + len(sentence) + 1 > max_chars:
            out.append(cur)
            cur = sentence
        else:
            cur = f"{cur} {sentence}".strip()
    return out + ([cur] if cur else [])


def chunk_markdown(source: str, markdown: str, max_chars: int = 700) -> list[Chunk]:
    """Uma seção (## título) vira um ou mais trechos; o título entra no texto para dar contexto."""
    title, heading, body = "", "", []
    sections: list[tuple[str, list[str]]] = []

    def flush():
        if body:
            sections.append((heading, body.copy()))
        body.clear()

    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            heading = line[3:].strip()
        elif line.strip():
            body.append(line.strip())
    flush()

    stem = Path(source).stem
    chunks: list[Chunk] = []
    for sec_heading, lines in sections:
        packed, cur = [], ""
        for para in lines:
            for piece in _split_long(para, max_chars):
                if cur and len(cur) + len(piece) + 1 > max_chars:
                    packed.append(cur)
                    cur = piece
                else:
                    cur = f"{cur} {piece}".strip()
        if cur:
            packed.append(cur)
        for part in packed:
            label = f"{title} > {sec_heading}" if sec_heading else title
            chunks.append(Chunk(f"{stem}#{len(chunks) + 1}", source, label, f"{label}\n{part}"))
    return chunks


def load_chunks(docs_dir: str | Path, max_chars: int = 700) -> list[Chunk]:
    paths = sorted(Path(docs_dir).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"nenhum .md em {docs_dir}")
    return [c for p in paths for c in chunk_markdown(p.name, p.read_text(encoding="utf-8"), max_chars)]
