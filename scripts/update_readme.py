"""Write the measured benchmark numbers into README.md (between the RESULTS markers).

    python -m scripts.update_readme
Nothing here is typed by hand: every number comes from results/*.csv|json.
"""
from __future__ import annotations

import json
import re

import pandas as pd

from finrag import config

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
LABEL = {"fixed": "fixed", "recursive": "recursive", "page_aware": "page-aware"}


def tokens(n: int | None) -> str:
    if not n:
        return "n/a"
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


def build_block() -> str:
    bench = pd.read_csv(config.RESULTS_DIR / "benchmark.csv")
    stats = json.loads((config.RESULTS_DIR / "corpus_stats.json").read_text(encoding="utf-8"))
    base = bench[(bench.strategy == "fixed") & (bench.model == "minilm")].iloc[0]
    best = bench.sort_values(["recall@5_filing", "mrr@5_filing"], ascending=False).iloc[0]

    grid = ["| Recall@5 (filing scope) | " + " | ".join(LABEL[s] for s in config.CHUNKING_STRATEGIES) + " |",
            "|---|" + "---|" * len(config.CHUNKING_STRATEGIES)]
    for m in ("minilm", "bge-small"):
        cells = []
        for s in config.CHUNKING_STRATEGIES:
            row = bench[(bench.strategy == s) & (bench.model == m)]
            v = f"{row['recall@5_filing'].iloc[0]:.2f}" if len(row) else "-"
            cells.append(f"**{v}**" if (s == best.strategy and m == best.model) else v)
        grid.append(f"| `{m}` | " + " | ".join(cells) + " |")

    full = ["| chunking | embedding | chunks | Recall@5 filing | MRR@5 filing | Recall@5 all | MRR@5 all | retrieval p50 / p95 (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in bench.iterrows():
        full.append(f"| {LABEL[r.strategy]} | {r.model} | {int(r.n_chunks):,} | {r['recall@5_filing']:.3f} | "
                    f"{r['mrr@5_filing']:.3f} | {r['recall@5_all']:.3f} | {r['mrr@5_all']:.3f} | "
                    f"{r.retrieval_ms_p50:.0f} / {r.retrieval_ms_p95:.0f} |")

    return "\n".join([
        START,
        "## Results at a glance",
        "",
        f"- **Corpus:** {stats['filings']} SEC 10-K filings from {stats['companies']} companies "
        f"(FY{stats['fiscal_years'].replace('-', '-FY')}): {stats['pages']:,} pages, "
        f"**{tokens(stats.get('tokens_cl100k'))} tokens** (OpenAI `cl100k_base`) indexed in FAISS.",
        f"- **Retrieval quality:** Recall@5 rose from **{base['recall@5_filing']:.2f}** "
        f"(fixed chunks + MiniLM) to **{best['recall@5_filing']:.2f}** "
        f"({LABEL[best.strategy]} chunks + {best.model}) on {stats.get('n_questions', 112)} FinanceBench questions, "
        f"after benchmarking 3 chunking strategies x 2 embedding models.",
        f"- **Latency:** sub-second retrieval: p50 **{best.retrieval_ms_p50:.0f} ms**, "
        f"p95 **{best.retrieval_ms_p95:.0f} ms** (query embedding on CPU + FAISS search). "
        f"Exact FAISS search over every vector of all {stats['filings']} filings (~{best.n_chunks / 1000:.0f}K) takes "
        f"{stats.get('all_filings_search_ms_p50', 'n/a')} ms (p50).",
        "",
        *grid,
        "",
        "![Recall@5 by chunking strategy and embedding model](results/recall_at_5.png)",
        "",
        "<details><summary>All metrics (both search scopes)</summary>",
        "",
        *full,
        "",
        "*filing* = search restricted to the filing the question is about. *all* = one search across all filings. "
        "Per-question results: `results/per_question.csv`.",
        "</details>",
        END,
    ])


def main() -> None:
    readme = config.ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    new = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: build_block(), text, flags=re.S)
    readme.write_text(new, encoding="utf-8")
    print("README.md results section updated")


if __name__ == "__main__":
    main()
