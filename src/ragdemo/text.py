"""Normalização e tokenização compartilhadas pelo BM25 e pelo embedder local."""
import re
import unicodedata

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a o as os um uma uns umas de do da dos das em no na nos nas por para com sem sob sobre e ou que se "
    "eu meu minha meus minhas voce ele ela eles elas nao sim ao aos ser ter tem tenho posso pode quanto "
    "quantos quantas qual quais como quando onde mais muito ja foi sao esta estao ha mas pelo pela pelos "
    "pelas seu sua seus suas isso esse essa este".split()
)


def normalize(s: str) -> str:
    """Minúsculas e sem acentos."""
    decomposed = unicodedata.normalize("NFKD", s)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def tokens(s: str) -> list[str]:
    """Tokens sem stopwords, com radical aproximado (5 primeiros caracteres)."""
    out = []
    for t in _TOKEN.findall(normalize(s)):
        if t in _STOP:
            continue
        out.append(t[:5] if len(t) > 5 else t)  # shortcut: radical por truncamento, trocar por stemmer RSLP se precisar de mais recall
    return out
