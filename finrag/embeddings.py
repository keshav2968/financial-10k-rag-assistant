"""Step 3: text -> vectors.

Default backend is fastembed: it runs the open-source models as ONNX on the CPU,
so the whole project costs nothing and needs no GPU or PyTorch install.
OpenAI embeddings are supported through LangChain if you set OPENAI_API_KEY.
All vectors are L2-normalised so inner product == cosine similarity.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from . import config


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class Embedder:
    def __init__(self, model_key: str = config.DEFAULT_MODEL, threads: int | None = None):
        if model_key not in config.EMBEDDING_MODELS:
            raise ValueError(f"unknown model {model_key!r}")
        self.spec = config.EMBEDDING_MODELS[model_key]
        self.key = model_key
        if self.spec.provider == "fastembed":
            from fastembed import TextEmbedding

            kwargs = {"threads": threads}
            local = config.local_model_dir(model_key)
            if local:  # offline copy of the ONNX files
                kwargs["specific_model_path"] = local
            self._model = TextEmbedding(model_name=self.spec.name, **kwargs)
        elif self.spec.provider == "openai":
            from langchain_openai import OpenAIEmbeddings

            self._model = OpenAIEmbeddings(model=self.spec.name)
        else:
            raise ValueError(self.spec.provider)

    @property
    def dim(self) -> int:
        return self.spec.dim

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 64,
        progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        out: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            out.append(self._embed_batch(batch, batch_size))
            if progress:
                progress(min(start + batch_size, len(texts)), len(texts))
        return _normalize(np.vstack(out)) if out else np.zeros((0, self.dim), "float32")

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: Iterable[str]) -> np.ndarray:
        texts = [self.spec.query_prefix + t for t in texts]
        return _normalize(self._embed_batch(texts, 64))

    def _embed_batch(self, texts: list[str], batch_size: int) -> np.ndarray:
        if self.spec.provider == "fastembed":
            return np.array(list(self._model.embed(texts, batch_size=batch_size)), dtype="float32")
        return np.array(self._model.embed_documents(texts), dtype="float32")
