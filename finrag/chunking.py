"""Step 2: the three chunking strategies we benchmark.

  fixed      - slice the whole filing into 1,000-char windows. Ignores sentences,
               tables and page breaks. This is the naive baseline.
  recursive  - LangChain's RecursiveCharacterTextSplitter over the whole filing.
               Prefers to break on paragraphs -> lines -> sentences -> words, with
               150 chars of overlap so facts on a boundary are not lost.
  page_aware - same recursive splitter but run *inside each page* (a chunk never
               spans two pages) and every chunk gets a short header such as
               "3M | 10-K | FY2018 | page 60". 10-K pages often hold one table or
               section, and the header tells the embedding model which company and
               year the numbers belong to - the chunk body alone never says that.
"""
from __future__ import annotations

import bisect
from dataclasses import asdict, dataclass

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

PAGE_SEP = "\n\n"


@dataclass
class Chunk:
    doc_name: str
    company: str
    fiscal_year: int
    page_start: int
    page_end: int
    text: str        # what we show to the user / the LLM
    embed_text: str  # what we embed (may include a contextual header)


def _recursive_splitter(add_start_index: bool) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=add_start_index,
    )


def _join_pages(pages: list[str]) -> tuple[str, list[int]]:
    """Concatenate pages and remember the character offset where each page starts."""
    offsets, parts, pos = [], [], 0
    for text in pages:
        offsets.append(pos)
        parts.append(text)
        pos += len(text) + len(PAGE_SEP)
    return PAGE_SEP.join(parts), offsets


def _page_of(offset: int, page_offsets: list[int]) -> int:
    return bisect.bisect_right(page_offsets, offset) - 1


def header(company: str, fiscal_year: int, page: int) -> str:
    return f"{company} | Form 10-K | FY{fiscal_year} | page {page + 1}"


def chunk_document(doc: pd.DataFrame, strategy: str) -> list[Chunk]:
    """Chunk one filing. `doc` = rows of the page table for a single doc_name."""
    doc = doc.sort_values("page")
    name, company, fy = doc["doc_name"].iloc[0], doc["company"].iloc[0], int(doc["fiscal_year"].iloc[0])
    pages = doc["text"].tolist()
    chunks: list[Chunk] = []

    if strategy == "page_aware":
        splitter = _recursive_splitter(add_start_index=False)
        for page_no, text in zip(doc["page"], pages):
            for piece in splitter.split_text(text):
                if len(piece.strip()) < 30:  # skip page-number-only fragments
                    continue
                h = header(company, fy, int(page_no))
                chunks.append(Chunk(name, company, fy, int(page_no), int(page_no), piece, f"{h}\n{piece}"))
        return chunks

    full, offsets = _join_pages(pages)
    if strategy == "fixed":
        spans = [(i, full[i : i + config.CHUNK_SIZE]) for i in range(0, len(full), config.CHUNK_SIZE)]
    elif strategy == "recursive":
        docs = _recursive_splitter(add_start_index=True).create_documents([full])
        spans = [(d.metadata["start_index"], d.page_content) for d in docs]
    else:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {config.CHUNKING_STRATEGIES}")

    for start, piece in spans:
        if len(piece.strip()) < 30:
            continue
        p0 = _page_of(start, offsets)
        p1 = _page_of(start + len(piece) - 1, offsets)
        chunks.append(Chunk(name, company, fy, p0, p1, piece, piece))
    return chunks


def chunk_corpus(pages: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Chunk every filing. Rows stay grouped by filing (needed for fast filtering)."""
    out: list[dict] = []
    for _, doc in pages.groupby("doc_name", sort=True):
        out.extend(asdict(c) for c in chunk_document(doc, strategy))
    return pd.DataFrame(out)
