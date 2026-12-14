"""Linha de comando: rag ingest | ask | eval."""
import argparse
import os
import sys
from pathlib import Path

from .corpus import load_chunks
from .embeddings import GeminiEmbedder, HashEmbedder
from .evaluate import evaluate, load_golden, sweep
from .generate import ExtractiveGenerator, GeminiGenerator
from .pipeline import Pipeline
from .retrieve import Retriever
from .store import BigQueryStore, MemoryStore

DEFAULT_MIN_SCORE = {"local": 0.15, "gemini": 0.55}  # gemini: valor inicial, calibrar com `rag eval --sweep`


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _embedder(kind: str):
    return GeminiEmbedder() if kind == "gemini" else HashEmbedder()


def _index_path(args) -> Path:
    return Path(args.index_dir) / f"index-{args.embedder}.json"


def cmd_ingest(args) -> None:
    chunks = load_chunks(args.docs)
    emb = _embedder(args.embedder)
    if isinstance(emb, HashEmbedder):
        emb.fit([c.text for c in chunks])
    vectors = emb.embed_documents([c.text for c in chunks])
    if args.store == "bigquery":
        BigQueryStore(args.table).ingest(chunks, vectors)
        print(f"{len(chunks)} trechos enviados para {args.table}")
    else:
        MemoryStore(chunks, vectors).save(_index_path(args), emb.name, emb.state())
        print(f"{len(chunks)} trechos indexados em {_index_path(args)}")


def _pipeline(args) -> Pipeline:
    if args.store == "bigquery":
        store, emb = BigQueryStore(args.table), _embedder(args.embedder)
    else:
        path = _index_path(args)
        if not path.exists():
            cmd_ingest(args)
        store, name, state = MemoryStore.load(path)
        emb = HashEmbedder.from_state(state) if args.embedder == "local" else GeminiEmbedder()
        if name != emb.name:
            sys.exit(f"índice criado com {name}; rode `rag ingest` de novo para {emb.name}")
    gen = GeminiGenerator(model=_env("RAG_GEMINI_MODEL", "gemini-2.5-flash")) if args.generator == "gemini" else ExtractiveGenerator()
    min_score = args.min_score if args.min_score is not None else DEFAULT_MIN_SCORE[args.embedder]
    return Pipeline(Retriever(store, emb, k=args.k), gen, min_score)


def cmd_ask(args) -> None:
    a = _pipeline(args).ask(args.question)
    print(a.text)
    if a.citations:
        by_id = {h.chunk.id: h.chunk for h in a.hits}
        print("\nFontes:")
        for cid in a.citations:
            print(f"  [{cid}] {by_id[cid].heading}")
    if a.invalid_citations:
        print(f"\nAtenção: citações que não existem nos trechos recuperados: {a.invalid_citations}")


def cmd_eval(args) -> None:
    pipe, golden = _pipeline(args), load_golden(args.golden)
    if args.sweep:
        print("min_score  recusa_indevida  recusa_correta")
        for r in sweep(pipe, golden, [round(0.05 * i, 2) for i in range(0, 15)]):
            print(f"{r['min_score']:>9.2f}  {r['recusa_indevida']:>15.0%}  {r['recusa_correta']:>14.0%}")
        return
    r = evaluate(pipe, golden)
    for key, val in r.items():
        if key != "falhas":
            print(f"{key:<26}{val:.0%}" if isinstance(val, float) else f"{key:<26}{val}")
    for q, why in r["falhas"]:
        print(f"  - {q} ({why})")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rag", description=__doc__)
    p.add_argument("--embedder", choices=["local", "gemini"], default=_env("RAG_EMBEDDER", "local"))
    p.add_argument("--generator", choices=["extractive", "gemini"], default=_env("RAG_GENERATOR", "extractive"))
    p.add_argument("--store", choices=["memory", "bigquery"], default=_env("RAG_STORE", "memory"))
    p.add_argument("--table", default=_env("RAG_BQ_TABLE", ""), help="projeto.dataset.tabela (store bigquery)")
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--index-dir", default=".rag")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--min-score", type=float, default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest").set_defaults(fn=cmd_ingest)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.set_defaults(fn=cmd_ask)
    ev = sub.add_parser("eval")
    ev.add_argument("--golden", default="data/golden.jsonl")
    ev.add_argument("--sweep", action="store_true")
    ev.set_defaults(fn=cmd_eval)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
