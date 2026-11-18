"""Retrieval metrics against FinanceBench's labelled evidence pages.

A retrieved chunk is *relevant* when it comes from a page that FinanceBench
marks as evidence for the question (same filing, page range overlaps).

Recall@k = (# evidence pages covered by the top-k chunks) / (# evidence pages),
           averaged over questions. Most questions have exactly one evidence
           page, so for them this is simply "did the right page show up in the
           top k?".
MRR@k    = 1 / rank of the first relevant chunk (0 if none in the top k).
"""
from __future__ import annotations


def evidence_pages(question: dict) -> set[tuple[str, int]]:
    return {(e["doc_name"], int(e["evidence_page_num"])) for e in question["evidence"]}


def chunk_pages(row: dict) -> set[tuple[str, int]]:
    return {(row["doc_name"], p) for p in range(int(row["page_start"]), int(row["page_end"]) + 1)}


def recall_at_k(retrieved_rows: list[dict], gold: set[tuple[str, int]], k: int = 5) -> float:
    covered: set[tuple[str, int]] = set()
    for row in retrieved_rows[:k]:
        covered |= chunk_pages(row) & gold
    return len(covered) / len(gold) if gold else 0.0


def reciprocal_rank(retrieved_rows: list[dict], gold: set[tuple[str, int]], k: int = 5) -> float:
    for rank, row in enumerate(retrieved_rows[:k], start=1):
        if chunk_pages(row) & gold:
            return 1.0 / rank
    return 0.0
