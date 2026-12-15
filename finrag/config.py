"""Central configuration: paths, embedding models and chunking settings.

Everything tunable lives here so experiments are easy to reproduce and explain.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
QUESTIONS_PATH = DATA_DIR / "financebench_open_source.jsonl"
DOC_INFO_PATH = DATA_DIR / "financebench_document_information.jsonl"
CORPUS_PATH = DATA_DIR / "corpus" / "pages.parquet"
INDEX_DIR = DATA_DIR / "indexes"
RESULTS_DIR = ROOT / "results"
# Small, committed copy of the best index + questions, used by the hosted demo
# when data/ (git-ignored) has not been built. Created by scripts/export_deploy_index.py
DEPLOY_DIR = ROOT / "deploy"

FINANCEBENCH_RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"


# ---------------------------------------------------------------- embedding models
@dataclass(frozen=True)
class EmbeddingModel:
    key: str             # short name used in folder names / UI
    name: str            # model id understood by the provider
    provider: str        # "fastembed" (free, local ONNX) or "openai" (paid API)
    dim: int
    max_tokens: int
    query_prefix: str = ""  # bge models expect an instruction in front of queries


EMBEDDING_MODELS: dict[str, EmbeddingModel] = {
    "minilm": EmbeddingModel(
        key="minilm",
        name="sentence-transformers/all-MiniLM-L6-v2",
        provider="fastembed",
        dim=384,
        max_tokens=256,
    ),
    "bge-small": EmbeddingModel(
        key="bge-small",
        name="BAAI/bge-small-en-v1.5",
        provider="fastembed",
        dim=384,
        max_tokens=512,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    # Optional: needs OPENAI_API_KEY (costs ~$0.02 per 1M tokens). Not required.
    "openai-small": EmbeddingModel(
        key="openai-small",
        name="text-embedding-3-small",
        provider="openai",
        dim=1536,
        max_tokens=8191,
    ),
}

# ------------------------------------------------------------------------ chunking
CHUNKING_STRATEGIES = ("fixed", "recursive", "page_aware")
CHUNK_SIZE = 1000      # characters (~220 tokens)
CHUNK_OVERLAP = 150    # characters, used by recursive + page_aware

STRATEGY_DESCRIPTIONS = {
    "fixed": "Fixed 1,000-char windows over the whole filing, no overlap (naive baseline)",
    "recursive": "LangChain RecursiveCharacterTextSplitter, 1,000 chars, 150 overlap",
    "page_aware": "Recursive split inside each page + contextual header (company, FY, page)",
}

# Best filing-scoped Recall@5 in results/benchmark.csv (0.527) -> app default.
# (page_aware + bge-small wins the harder all-filings scope: 0.366 vs 0.344.)
DEFAULT_STRATEGY = "recursive"
DEFAULT_MODEL = "bge-small"
TOP_K = 5


def index_path(strategy: str, model_key: str) -> Path:
    """Locally built index if present, else the committed deploy copy."""
    name = f"{strategy}__{model_key}"
    local = INDEX_DIR / name
    if local.exists() or not (DEPLOY_DIR / "indexes" / name).exists():
        return local
    return DEPLOY_DIR / "indexes" / name


def questions_path() -> Path:
    if QUESTIONS_PATH.exists() or not (DEPLOY_DIR / QUESTIONS_PATH.name).exists():
        return QUESTIONS_PATH
    return DEPLOY_DIR / QUESTIONS_PATH.name


def local_model_dir(model_key: str) -> str | None:
    """Optional offline mode: FINRAG_LOCAL_MODELS=/path/with/<model_key>/ folders."""
    base = os.getenv("FINRAG_LOCAL_MODELS")
    if base and (Path(base) / model_key).exists():
        return str(Path(base) / model_key)
    return None
