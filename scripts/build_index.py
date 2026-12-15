"""Parse PDFs -> chunk -> embed -> FAISS index on disk.

    python -m scripts.build_index                      # default (page_aware + bge-small)
    python -m scripts.build_index --strategy fixed --model minilm
    python -m scripts.build_index --all                # all 3 x 2 configs for the benchmark
"""
from __future__ import annotations

import argparse
import time

from finrag import config
from finrag.chunking import chunk_corpus
from finrag.embeddings import Embedder
from finrag.index import VectorIndex
from finrag.ingest import build_corpus, load_corpus


def ensure_corpus():
    if config.CORPUS_PATH.exists():
        return load_corpus()
    t0 = time.time()
    pages = build_corpus()
    config.CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pages.to_parquet(config.CORPUS_PATH, index=False)
    print(f"parsed {pages.doc_name.nunique()} filings / {len(pages)} pages in {time.time() - t0:.0f}s")
    return pages


def build(strategy: str, model_key: str, force: bool = False) -> None:
    out = config.INDEX_DIR / f"{strategy}__{model_key}"  # always build locally
    if (out / "index.faiss").exists() and not force:
        print(f"skip {out.name} (exists, use --force to rebuild)")
        return
    pages = ensure_corpus()
    chunks = chunk_corpus(pages, strategy)
    print(f"{strategy}: {len(chunks):,} chunks")

    embedder = Embedder(model_key)
    t0 = time.time()
    last = [0.0]

    def progress(done, total):
        if time.time() - last[0] > 30 or done == total:
            last[0] = time.time()
            print(f"  {model_key}: {done:,}/{total:,} embedded ({time.time() - t0:.0f}s)", flush=True)

    vectors = embedder.embed_documents(chunks["embed_text"].tolist(), progress=progress)
    meta = {
        "strategy": strategy,
        "model_key": model_key,
        "model_name": embedder.spec.name,
        "dim": int(vectors.shape[1]),
        "n_chunks": len(chunks),
        "n_filings": int(chunks.doc_name.nunique()),
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "embed_seconds": round(time.time() - t0, 1),
    }
    VectorIndex.build(chunks, vectors, meta).save(out)
    print(f"saved {out} ({meta['embed_seconds']}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default=config.DEFAULT_STRATEGY, choices=config.CHUNKING_STRATEGIES)
    ap.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.EMBEDDING_MODELS))
    ap.add_argument("--all", action="store_true", help="build all strategy x free-model combinations")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.all:
        for model_key in ("minilm", "bge-small"):
            for strategy in config.CHUNKING_STRATEGIES:
                build(strategy, model_key, args.force)
    else:
        build(args.strategy, args.model, args.force)


if __name__ == "__main__":
    main()
