"""Step 1 of the pipeline: turn 10-K PDFs into a clean page-level table.

Each row = one PDF page with metadata (company, fiscal year, sector, page number).
Keeping the page number is what lets us (a) cite sources in the UI and
(b) score retrieval against FinanceBench's page-level evidence labels.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pymupdf

from . import config

_WS = re.compile(r"[ \t ]+")
_NEWLINES = re.compile(r"\n\s*\n+")


def clean_text(text: str) -> str:
    """PDF tables come out as one token per line with lots of padding.
    Collapse runs of spaces and blank lines so chunks carry real content."""
    text = text.replace("\r", "\n")
    text = _WS.sub(" ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    text = "\n".join(ln for ln in lines if ln)
    return _NEWLINES.sub("\n", text).strip()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions(only_10k: bool = True) -> list[dict]:
    qs = read_jsonl(config.questions_path())
    if only_10k:
        qs = [q for q in qs if q["doc_name"].endswith("_10K")]
    return qs


def tenk_doc_names() -> list[str]:
    """The 10-K filings that FinanceBench asks questions about (64 filings)."""
    return sorted({q["doc_name"] for q in load_questions(only_10k=True)})


def parse_pdf(path: Path) -> list[str]:
    with pymupdf.open(path) as doc:
        return [clean_text(page.get_text()) for page in doc]


def build_corpus(doc_names: list[str] | None = None) -> pd.DataFrame:
    doc_names = doc_names or tenk_doc_names()
    info = {d["doc_name"]: d for d in read_jsonl(config.DOC_INFO_PATH)}
    rows = []
    for name in doc_names:
        meta = info.get(name, {})
        pages = parse_pdf(config.PDF_DIR / f"{name}.pdf")
        for i, text in enumerate(pages):
            rows.append(
                {
                    "doc_name": name,
                    "company": meta.get("company", name.split("_")[0]),
                    "fiscal_year": int(meta.get("doc_period", name.split("_")[-2])),
                    "sector": meta.get("gics_sector", ""),
                    "page": i,  # 0-indexed, same convention as FinanceBench
                    "text": text,
                }
            )
    return pd.DataFrame(rows)


def load_corpus() -> pd.DataFrame:
    if not config.CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"{config.CORPUS_PATH} missing - run `python -m scripts.build_index` first."
        )
    return pd.read_parquet(config.CORPUS_PATH)
