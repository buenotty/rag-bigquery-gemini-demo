# rag-bigquery-gemini-demo

RAG sobre documentos internos com **busca híbrida** (BM25 + vetores), **citações**, **recusa quando não há evidência** e **avaliação contra gabarito**.
Os dados são **100% sintéticos** (8 políticas de uma empresa fictícia, a Aurora Pay). Nada aqui vem de empresa ou cliente real.

*English: a small RAG demo with hybrid retrieval, citations, refusal when evidence is missing and an evaluation harness. Runs offline by default; Gemini and BigQuery backends are optional. All data is synthetic.*

## Como funciona

```mermaid
flowchart LR
    D[Documentos .md] --> C[Chunks por seção]
    C --> E[Embedder<br/>local ou Gemini]
    E --> S[(Store<br/>memória ou BigQuery)]
    Q[Pergunta] --> R[Busca híbrida<br/>BM25 + vetor + RRF]
    S --> R
    R --> G{Similaridade<br/>>= min_score?}
    G -->|não| X[Recusa]
    G -->|sim| A[Geração<br/>extrativa ou Gemini]
    A --> O[Resposta com citações]
```

1. **Chunks por seção**: cada `##` vira um trecho, com o título no texto para dar contexto.
2. **Busca híbrida**: BM25 e similaridade de cosseno rodam em paralelo e se combinam por *Reciprocal Rank Fusion*. O lexical pega números e siglas (`P1`, `R$ 80`); o vetor pega paráfrase.
3. **Portão de evidência**: se nenhum trecho passa de `min_score` de similaridade, o sistema recusa em vez de deixar o modelo inventar.
4. **Citações verificáveis**: a resposta cita ids de trecho (`[reembolso-despesas#1]`). Citação que não existe entre os trechos recuperados é marcada como inválida.

## Rodando (sem chave, sem rede)

```bash
pip install -e ".[dev]"
rag ask "Quanto tempo tenho para pedir reembolso?"
rag eval
pytest -q
```

Com Docker: `docker build -t rag . && docker run --rm rag`.

## Resultados medidos

Backend local (embedder TF-IDF com hashing + gerador extrativo, sem LLM), 24 perguntas com resposta e 6 fora do escopo, `min_score = 0.15`:

| Métrica | Resultado |
|---|---|
| Documento certo em 1º lugar (hit@1) | 96% |
| Documento certo entre os 4 recuperados (hit@4) | 100% |
| MRR | 98% |
| Resposta com o fato esperado | 83% |
| Citação válida do documento certo | 92% |
| Recusa indevida (pergunta com resposta) | 8% |
| Recusa correta (pergunta fora do escopo) | 67% |

O que isso mostra, e o que não mostra:

- **A recuperação é boa; o portão de recusa não.** Varrendo o limiar (`rag eval --sweep`), nenhum valor zera a recusa indevida e chega a 100% de recusa correta: em 0,15 são 8% e 67%; em 0,25, 46% e 100%. O embedder local não entende significado, só vocabulário, então perguntas fora do escopo com palavras comuns (`empresa`, `stock options`) parecem relevantes. É para isso que servem embeddings de verdade.
- **O gerador extrativo só devolve frases.** Duas das quatro falhas são ele escolhendo a frase errada dentro do trecho certo. Um LLM resolve isso.
- **O limiar foi escolhido nas mesmas 30 perguntas** que medem o resultado, e 30 é pouco. Trate os números como baseline, não como estimativa de produção.
- **Não medi os backends Gemini e BigQuery contra a API real.** Eles são testados com clientes simulados (formato da chamada, normalização, lotes, `task_type`, parsing de citações, SQL do `VECTOR_SEARCH`), não com a nuvem. O `min_score` de 0,55 para o Gemini é um ponto de partida: calibre com `rag eval --sweep`.

## Usando Gemini e BigQuery

```bash
pip install -e ".[gcp]"
export GEMINI_API_KEY=...            # ou Vertex AI: veja .env.example
rag --embedder gemini --generator gemini ingest
rag --embedder gemini --generator gemini eval --sweep   # calibre o min_score
rag --embedder gemini --generator gemini --min-score 0.6 eval

# vetores no BigQuery (usa as credenciais padrão do gcloud)
rag --embedder gemini --store bigquery --table meu-projeto.meu_dataset.chunks ingest
rag --embedder gemini --generator gemini --store bigquery --table meu-projeto.meu_dataset.chunks ask "..."
```

Modelos padrão: `gemini-embedding-001` (768 dimensões, vetores normalizados no cliente) e `gemini-2.5-flash` (`RAG_GEMINI_MODEL`).

## Estrutura

```text
src/ragdemo/
  corpus.py      leitura dos .md e divisão em trechos
  embeddings.py  HashEmbedder (local) e GeminiEmbedder
  store.py       MemoryStore (JSON) e BigQueryStore (VECTOR_SEARCH)
  retrieve.py    BM25 + denso + RRF
  generate.py    ExtractiveGenerator e GeminiGenerator, citações
  pipeline.py    portão de evidência
  evaluate.py    métricas e varredura do limiar
  cli.py         rag ingest | ask | eval
data/docs/       corpus sintético
data/golden.jsonl  30 perguntas com fonte e termos esperados
tests/           14 testes, incluindo pisos de métrica e clientes simulados do Google
```

## Limitações

- Corpus pequeno (29 trechos): a busca densa é exata em memória, sem índice aproximado.
- O radical por truncamento (5 letras) é grosseiro; troque por um stemmer RSLP se precisar de mais recall em português.
- Sem reranker, sem consultas em várias etapas, sem histórico de conversa.

## Licença

MIT.
