import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class FakeEmbedder:
    """Deterministic bag-of-words embedder so tests run offline and instantly."""

    key = "fake"
    dim = 64

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for word in text.lower().split():
            v[hash(word.strip(".,:|")) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts, **_):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)

    def embed_queries(self, texts):
        return self.embed_documents(list(texts))


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def pages():
    """Two tiny 'filings' with three pages each."""
    rows = []
    for company, fy in (("ACME", 2022), ("GLOBEX", 2021)):
        name = f"{company}_{fy}_10K"
        texts = [
            f"{company} annual report. Item 1 Business. We sell anvils and rockets worldwide.",
            f"Consolidated statement of cash flows. Purchases of property plant and equipment 1,577. "
            f"Depreciation and amortization 1,488. {company} capital expenditure grew.",
            "Risk factors. Competition, supply chain disruption and foreign exchange risk. " * 30,
        ]
        for i, t in enumerate(texts):
            rows.append({"doc_name": name, "company": company, "fiscal_year": fy, "sector": "X", "page": i, "text": t})
    return pd.DataFrame(rows)
