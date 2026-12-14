from ragdemo.corpus import chunk_markdown
from ragdemo.retrieve import BM25
from ragdemo.text import normalize, tokens


def test_tokens_remove_acentos_stopwords_e_aplicam_radical():
    assert normalize("Férias Ação") == "ferias acao"
    assert tokens("Quanto tempo para o reembolso?") == ["tempo", "reemb"]


def test_chunking_por_secao_mantem_titulo_e_ids_unicos():
    md = "# Doc\n\n## A\nPrimeira.\n\n## B\nSegunda."
    chunks = chunk_markdown("doc.md", md)
    assert [c.id for c in chunks] == ["doc#1", "doc#2"]
    assert chunks[0].text.startswith("Doc > A\n")


def test_chunking_divide_paragrafo_longo():
    md = "# D\n## S\n" + " ".join(f"Frase número {i}." for i in range(60))
    chunks = chunk_markdown("d.md", md, max_chars=200)
    assert len(chunks) > 1 and all(len(c.text) <= 260 for c in chunks)


def test_bm25_prefere_documento_com_termo_raro():
    docs = [["gato", "casa"], ["cachorro", "casa"], ["peixe"]]
    s = BM25(docs).scores(["gato"])
    assert s[0] > s[1] == s[2] == 0
