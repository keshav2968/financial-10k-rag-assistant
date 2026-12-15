from langchain_core.language_models.fake_chat_models import FakeListChatModel

from finrag.chunking import chunk_corpus
from finrag.evaluation import evidence_pages, recall_at_k, reciprocal_rank
from finrag.index import VectorIndex
from finrag.rag import RAGPipeline, format_context


def build(pages, embedder, strategy="page_aware"):
    chunks = chunk_corpus(pages, strategy)
    vecs = embedder.embed_documents(chunks["embed_text"].tolist())
    return VectorIndex.build(chunks, vecs, {"strategy": strategy})


def test_filing_filter_only_returns_that_filing(pages, fake_embedder):
    idx = build(pages, fake_embedder)
    q = fake_embedder.embed_query("capital expenditure purchases of property plant and equipment")
    hits = idx.search(q, k=5, doc_names=["GLOBEX_2021_10K"])
    assert hits and {h.row["doc_name"] for h in hits} == {"GLOBEX_2021_10K"}
    assert hits[0].row["page_start"] == 1  # the cash-flow page wins
    multi = idx.search(q, k=50, doc_names=["GLOBEX_2021_10K", "ACME_2022_10K"])
    assert {h.row["doc_name"] for h in multi} == {"GLOBEX_2021_10K", "ACME_2022_10K"}


def test_scores_are_sorted_and_k_respected(pages, fake_embedder):
    idx = build(pages, fake_embedder)
    hits = idx.search(fake_embedder.embed_query("risk factors competition"), k=3)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)


def test_save_and_load_roundtrip(tmp_path, pages, fake_embedder):
    idx = build(pages, fake_embedder)
    idx.save(tmp_path / "ix")
    loaded = VectorIndex.load(tmp_path / "ix")
    q = fake_embedder.embed_query("anvils and rockets")
    assert [h.row["text"] for h in idx.search(q, 3)] == [h.row["text"] for h in loaded.search(q, 3)]
    assert loaded.filings == ["ACME_2022_10K", "GLOBEX_2021_10K"]


def test_recall_and_mrr():
    q = {"evidence": [{"doc_name": "A", "evidence_page_num": 5}, {"doc_name": "A", "evidence_page_num": 9}]}
    gold = evidence_pages(q)
    rows = [
        {"doc_name": "A", "page_start": 1, "page_end": 1},
        {"doc_name": "A", "page_start": 4, "page_end": 5},  # covers page 5
        {"doc_name": "B", "page_start": 9, "page_end": 9},  # wrong filing
    ]
    assert recall_at_k(rows, gold, k=5) == 0.5
    assert reciprocal_rank(rows, gold, k=5) == 0.5
    assert recall_at_k(rows, gold, k=1) == 0.0


def test_rag_pipeline_with_fake_llm(pages, fake_embedder):
    idx = build(pages, fake_embedder)
    llm = FakeListChatModel(responses=["Capex was 1,577 [1]."])
    rag = RAGPipeline(idx, fake_embedder, llm)
    answer, r = rag.answer("ACME capital expenditure", k=2, doc_names=["ACME_2022_10K"])
    assert answer == "Capex was 1,577 [1]."
    assert len(r.hits) == 2 and r.total_ms >= 0
    ctx = format_context(r.hits)
    assert ctx.startswith("[1] ACME 10-K FY2022, page")


def test_compact_export_matches_full_index(tmp_path, pages, fake_embedder):
    idx = build(pages, fake_embedder)
    idx.export_compact(tmp_path / "compact")
    assert not (tmp_path / "compact" / "index.faiss").exists()
    small = VectorIndex.load(tmp_path / "compact")
    assert "embed_text" not in small.chunks.columns
    q = fake_embedder.embed_query("capital expenditure purchases of property")
    assert [h.row["text"] for h in idx.search(q, 3)] == [h.row["text"] for h in small.search(q, 3)]


def test_index_path_falls_back_to_deploy_copy(tmp_path, monkeypatch):
    from finrag import config

    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "data" / "indexes")
    monkeypatch.setattr(config, "DEPLOY_DIR", tmp_path / "deploy")
    assert config.index_path("recursive", "bge-small") == tmp_path / "data/indexes/recursive__bge-small"
    (tmp_path / "deploy/indexes/recursive__bge-small").mkdir(parents=True)
    assert config.index_path("recursive", "bge-small") == tmp_path / "deploy/indexes/recursive__bge-small"
    (tmp_path / "data/indexes/recursive__bge-small").mkdir(parents=True)
    assert config.index_path("recursive", "bge-small") == tmp_path / "data/indexes/recursive__bge-small"
