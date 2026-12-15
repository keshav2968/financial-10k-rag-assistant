"""Export the best index into deploy/ so the hosted demo works without rebuilding.

    python -m scripts.export_deploy_index            # recursive + bge-small (the benchmark winner)

Writes float16 vectors (~35 MB) + a zstd chunk table + the 10-K questions used for
the example buttons. The app falls back to deploy/ when data/indexes is missing.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from finrag import config
from finrag.index import VectorIndex
from finrag.ingest import load_questions

KEEP = ("financebench_id", "company", "doc_name", "question_type", "question", "answer")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default=config.DEFAULT_STRATEGY)
    ap.add_argument("--model", default=config.DEFAULT_MODEL)
    args = ap.parse_args()

    name = f"{args.strategy}__{args.model}"
    src = VectorIndex.load(config.INDEX_DIR / name)
    out = config.DEPLOY_DIR / "indexes" / name
    src.export_compact(out)

    # sanity check: compact copy returns the same top-5 for 200 sample queries
    small = VectorIndex.load(out)
    rng = np.random.default_rng(0)
    ids = rng.choice(src.index.ntotal, 200, replace=False)
    queries = src.index.reconstruct_batch(ids)
    same = np.mean([
        [h.row["text"] for h in src.search(q, 5)] == [h.row["text"] for h in small.search(q, 5)] for q in queries
    ])
    print(f"exported {out} - identical top-5 for {same:.0%} of sample queries")

    qs = [{k: q[k] for k in KEEP} | {"evidence": [{"doc_name": e["doc_name"], "evidence_page_num": e["evidence_page_num"]}
                                                  for e in q["evidence"]]} for q in load_questions(only_10k=True)]
    dest = config.DEPLOY_DIR / config.QUESTIONS_PATH.name
    dest.write_text("\n".join(json.dumps(q) for q in qs) + "\n", encoding="utf-8")
    print(f"wrote {len(qs)} questions -> {dest}")


if __name__ == "__main__":
    main()
