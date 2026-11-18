import pytest

from finrag import config
from finrag.chunking import chunk_corpus, chunk_document
from finrag.ingest import clean_text


def test_clean_text_collapses_pdf_whitespace():
    raw = "Net income \n \n$\n   5,363 \n\n\n Total  assets"
    assert clean_text(raw) == "Net income\n$\n5,363\nTotal assets"


@pytest.mark.parametrize("strategy", config.CHUNKING_STRATEGIES)
def test_chunks_respect_size_and_keep_order(pages, strategy):
    chunks = chunk_corpus(pages, strategy)
    assert len(chunks) > 0
    assert chunks["text"].str.len().max() <= config.CHUNK_SIZE
    assert chunks["doc_name"].is_monotonic_increasing  # grouped by filing for FAISS id ranges
    assert (chunks["page_end"] >= chunks["page_start"]).all()


def test_page_aware_never_crosses_pages_and_has_header(pages):
    doc = pages[pages.doc_name == "ACME_2022_10K"]
    chunks = chunk_document(doc, "page_aware")
    assert all(c.page_start == c.page_end for c in chunks)
    assert all(c.embed_text.startswith("ACME | Form 10-K | FY2022 | page") for c in chunks)
    assert all(c.text in c.embed_text for c in chunks)


def test_page_mapping_for_whole_document_strategies(pages):
    doc = pages[pages.doc_name == "ACME_2022_10K"]
    for strategy in ("fixed", "recursive"):
        chunks = chunk_document(doc, strategy)
        first = chunks[0]
        assert first.page_start == 0
        # the cash-flow sentence lives on page 1 (0-indexed)
        cash = [c for c in chunks if "1,577" in c.text]
        assert cash and all(c.page_start <= 1 <= c.page_end for c in cash)


def test_recursive_uses_overlap(pages):
    doc = pages[pages.doc_name == "GLOBEX_2021_10K"]
    chunks = chunk_document(doc, "recursive")
    long_page = [c for c in chunks if c.page_start == 2]
    assert len(long_page) >= 2
    tail = long_page[0].text[-60:]
    assert tail.split()[-1] in long_page[1].text  # overlap carried into next chunk


def test_unknown_strategy_raises(pages):
    with pytest.raises(ValueError):
        chunk_document(pages[pages.doc_name == "ACME_2022_10K"], "semantic")
