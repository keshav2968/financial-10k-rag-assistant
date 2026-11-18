"""Step 5 + 6 glued together: question -> retrieve top-k chunks -> grounded answer.

The prompt numbers each retrieved chunk [1]..[k] and asks the model to answer
only from them and cite the numbers, so every claim can be traced to a page.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from . import config
from .embeddings import Embedder
from .index import Hit, VectorIndex

SYSTEM_PROMPT = """You are a financial analyst assistant answering questions about SEC 10-K filings.
Use ONLY the numbered context passages below. Cite passages inline like [1] or [2][3].
If the answer needs a calculation, show the inputs and the arithmetic.
If the context does not contain the answer, say so plainly - do not guess.
Keep the answer concise and state units (e.g. USD millions) and fiscal years."""

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "Context:\n{context}\n\nQuestion: {question}")]
)


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        r = h.row
        blocks.append(f"[{i}] {r['company']} 10-K FY{r['fiscal_year']}, page {int(r['page_start']) + 1}\n{r['text']}")
    return "\n\n".join(blocks)


@dataclass
class Retrieval:
    hits: list[Hit]
    embed_ms: float
    search_ms: float
    timings: dict = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        return self.embed_ms + self.search_ms


class RAGPipeline:
    def __init__(self, index: VectorIndex, embedder: Embedder, llm: BaseChatModel | None = None):
        self.index = index
        self.embedder = embedder
        self.llm = llm

    @classmethod
    def from_disk(cls, strategy: str = config.DEFAULT_STRATEGY, model_key: str = config.DEFAULT_MODEL,
                  llm: BaseChatModel | None = None) -> "RAGPipeline":
        return cls(VectorIndex.load(config.index_path(strategy, model_key)), Embedder(model_key), llm)

    def retrieve(self, question: str, k: int = config.TOP_K, doc_names: list[str] | None = None) -> Retrieval:
        t0 = time.perf_counter()
        qv = self.embedder.embed_query(question)
        embed_ms = (time.perf_counter() - t0) * 1000
        hits, search_ms = self.index.timed_search(qv, k, doc_names)
        return Retrieval(hits, embed_ms, search_ms)

    def stream_answer(self, question: str, hits: list[Hit]) -> Iterator[str]:
        if self.llm is None:
            raise RuntimeError("no LLM configured (retrieval-only mode)")
        messages = PROMPT.format_messages(context=format_context(hits), question=question)
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content

    def answer(self, question: str, k: int = config.TOP_K, doc_names: list[str] | None = None) -> tuple[str, Retrieval]:
        r = self.retrieve(question, k, doc_names)
        return "".join(self.stream_answer(question, r.hits)), r
