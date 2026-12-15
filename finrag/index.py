"""Step 4: FAISS vector index + chunk metadata.

We use IndexFlatIP (exact inner-product search). For a few tens of thousands of
384-d vectors an exact search takes a few milliseconds, so an approximate index
(IVF/HNSW) would add tuning work and recall loss for no visible speed-up.

Chunks are stored grouped by filing, so the vectors of one 10-K occupy a
contiguous id range [start, end). Restricting a search to one filing is then a
cheap `IDSelectorRange` - no second index per filing is needed.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


@dataclass
class Hit:
    rank: int
    score: float
    row: dict


class VectorIndex:
    def __init__(self, index: faiss.Index, chunks: pd.DataFrame, meta: dict):
        self.index = index
        self.chunks = chunks.reset_index(drop=True)
        self.meta = meta
        # doc_name -> (first_id, last_id + 1)
        grouped = self.chunks.reset_index().groupby("doc_name")["index"].agg(["min", "max"])
        self.doc_ranges = {d: (int(r["min"]), int(r["max"]) + 1) for d, r in grouped.iterrows()}

    # ------------------------------------------------------------------ build/io
    @classmethod
    def build(cls, chunks: pd.DataFrame, vectors: np.ndarray, meta: dict) -> "VectorIndex":
        assert len(chunks) == len(vectors), "one vector per chunk"
        assert chunks["doc_name"].is_monotonic_increasing, "chunks must be grouped by filing"
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype="float32"))
        return cls(index, chunks, meta)

    def export_compact(self, folder: Path) -> None:
        """Half the size on disk: float16 vectors + chunk table without embed_text."""
        folder.mkdir(parents=True, exist_ok=True)
        vectors = self.index.reconstruct_n(0, self.index.ntotal).astype("float16")
        np.save(folder / "vectors.f16.npy", vectors)
        self.chunks.drop(columns=["embed_text"], errors="ignore").to_parquet(
            folder / "chunks.parquet", index=False, compression="zstd")
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        self.chunks.to_parquet(folder / "chunks.parquet", index=False)
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "VectorIndex":
        if (folder / "index.faiss").exists():
            index = faiss.read_index(str(folder / "index.faiss"))
        else:  # compact deploy copy: float16 vectors, index rebuilt in ~0.1 s
            vectors = np.load(folder / "vectors.f16.npy").astype("float32")
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
        chunks = pd.read_parquet(folder / "chunks.parquet")
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        return cls(index, chunks, meta)

    # -------------------------------------------------------------------- search
    @property
    def filings(self) -> list[str]:
        return sorted(self.doc_ranges)

    def _selector(self, doc_names: list[str] | None):
        if not doc_names:
            return None
        if len(doc_names) == 1:
            start, end = self.doc_ranges[doc_names[0]]
            return faiss.IDSelectorRange(start, end)
        ids = np.concatenate([np.arange(*self.doc_ranges[d]) for d in doc_names]).astype("int64")
        return faiss.IDSelectorBatch(ids)

    def search(self, query_vec: np.ndarray, k: int = 5, doc_names: list[str] | None = None) -> list[Hit]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype="float32")
        sel = self._selector(doc_names)
        params = faiss.SearchParameters(sel=sel) if sel is not None else None
        scores, ids = self.index.search(q, k, params=params)
        hits = []
        for rank, (s, i) in enumerate(zip(scores[0], ids[0]), start=1):
            if i < 0:  # fewer than k results in the filtered range
                continue
            hits.append(Hit(rank, float(s), self.chunks.iloc[int(i)].to_dict()))
        return hits

    def timed_search(self, query_vec, k=5, doc_names=None) -> tuple[list[Hit], float]:
        t0 = time.perf_counter()
        hits = self.search(query_vec, k, doc_names)
        return hits, (time.perf_counter() - t0) * 1000
