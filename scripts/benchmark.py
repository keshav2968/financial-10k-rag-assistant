"""Benchmark retrieval quality + latency for every chunking x embedding config.

For each of FinanceBench's 112 questions about 10-K filings we retrieve the top-5
chunks and check whether they come from the labelled evidence page(s).

Two search scopes are reported:
  filing - search restricted to the filing the question is about (what the app
           does when you pick a company + year in the sidebar)
  all    - search across all 64 filings at once (harder: other companies'
           near-identical tables compete)

    python -m scripts.benchmark            # needs indexes from `build_index --all`
Outputs go to results/.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from finrag import config
from finrag.embeddings import Embedder
from finrag.evaluation import evidence_pages, recall_at_k, reciprocal_rank
from finrag.index import VectorIndex
from finrag.ingest import load_corpus, load_questions

K = 5


def corpus_stats() -> dict:
    pages = load_corpus()
    stats = {
        "filings": int(pages.doc_name.nunique()),
        "companies": int(pages.company.nunique()),
        "fiscal_years": f"{pages.fiscal_year.min()}-{pages.fiscal_year.max()}",
        "pages": int(len(pages)),
        "characters": int(pages.text.str.len().sum()),
    }
    try:  # OpenAI's tokenizer (cl100k_base), the usual way to quote "tokens"
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        stats["tokens_cl100k"] = int(sum(len(t) for t in enc.encode_batch(pages.text.tolist(), disallowed_special=())))
    except Exception as e:  # noqa: BLE001 - tokenizer download can fail offline
        print("tiktoken unavailable:", e)
    return stats


def evaluate(strategy: str, model_key: str, questions: list[dict]) -> tuple[dict, list[dict]]:
    index = VectorIndex.load(config.index_path(strategy, model_key))
    embedder = Embedder(model_key)
    embedder.embed_query("warm-up")  # first call loads the ONNX session

    rows, embed_ms, search_ms = [], [], []
    for q in questions:
        gold = evidence_pages(q)
        t0 = time.perf_counter()
        qv = embedder.embed_query(q["question"])
        embed_ms.append((time.perf_counter() - t0) * 1000)

        hits_doc, ms = index.timed_search(qv, K, doc_names=[q["doc_name"]])
        search_ms.append(ms)
        hits_all, _ = index.timed_search(qv, K)

        doc_rows = [h.row for h in hits_doc]
        all_rows = [h.row for h in hits_all]
        rows.append(
            {
                "strategy": strategy,
                "model": model_key,
                "financebench_id": q["financebench_id"],
                "doc_name": q["doc_name"],
                "question_type": q["question_type"],
                "recall_filing": recall_at_k(doc_rows, gold, K),
                "rr_filing": reciprocal_rank(doc_rows, gold, K),
                "recall_all": recall_at_k(all_rows, gold, K),
                "rr_all": reciprocal_rank(all_rows, gold, K),
                "retrieved_pages": ";".join(f"{r['page_start']}-{r['page_end']}" for r in doc_rows),
                "gold_pages": ";".join(str(p) for _, p in sorted(gold)),
            }
        )

    total = np.array(embed_ms) + np.array(search_ms)
    df = pd.DataFrame(rows)
    summary = {
        "strategy": strategy,
        "model": model_key,
        "n_chunks": index.index.ntotal,
        "recall@5_filing": round(df.recall_filing.mean(), 3),
        "mrr@5_filing": round(df.rr_filing.mean(), 3),
        "recall@5_all": round(df.recall_all.mean(), 3),
        "mrr@5_all": round(df.rr_all.mean(), 3),
        "faiss_search_ms_p50": round(float(np.percentile(search_ms, 50)), 2),
        "retrieval_ms_p50": round(float(np.percentile(total, 50)), 1),
        "retrieval_ms_p95": round(float(np.percentile(total, 95)), 1),
        "retrieval_ms_max": round(float(total.max()), 1),
    }
    return summary, rows


def global_search_latency(strategy: str, model_key: str, questions: list[dict]) -> dict:
    """Worst case for FAISS: brute-force over every vector of all 64 filings."""
    index = VectorIndex.load(config.index_path(strategy, model_key))
    qv = Embedder(model_key).embed_queries([q["question"] for q in questions])
    times = [index.timed_search(v, K)[1] for v in qv]
    return {"all_filings_search_ms_p50": round(float(np.percentile(times, 50)), 2),
            "all_filings_search_ms_p95": round(float(np.percentile(times, 95)), 2)}


def plot(summary: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = list(config.CHUNKING_STRATEGIES)
    models = list(summary.model.unique())
    x = np.arange(len(order))
    width = 0.38
    colors = {"minilm": "#9aa5b1", "bge-small": "#1f6feb"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for i, m in enumerate(models):
        vals = [summary[(summary.strategy == s) & (summary.model == m)]["recall@5_filing"].iloc[0] for s in order]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=m, color=colors.get(m, None))
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    ax.set_xticks(x, ["fixed", "recursive", "page-aware"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall@5 (filing-scoped)")
    ax.set_title("FinanceBench 10-K questions (n=112): chunking x embedding model")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "recall_at_5.png")


def main() -> None:
    config.RESULTS_DIR.mkdir(exist_ok=True)
    questions = load_questions(only_10k=True)
    print(f"{len(questions)} questions over {len({q['doc_name'] for q in questions})} 10-K filings")

    stats = corpus_stats()
    print(stats)

    summaries, all_rows = [], []
    for model_key in ("minilm", "bge-small"):
        for strategy in config.CHUNKING_STRATEGIES:
            if not (config.INDEX_DIR / f"{strategy}__{model_key}" / "index.faiss").exists():
                print(f"missing index {strategy}__{model_key}; run build_index --all")
                continue
            s, rows = evaluate(strategy, model_key, questions)
            print(s)
            summaries.append(s)
            all_rows.extend(rows)

    summary = pd.DataFrame(summaries)
    summary.to_csv(config.RESULTS_DIR / "benchmark.csv", index=False)
    pd.DataFrame(all_rows).to_csv(config.RESULTS_DIR / "per_question.csv", index=False)
    stats.update(global_search_latency(config.DEFAULT_STRATEGY, config.DEFAULT_MODEL, questions))
    stats["n_questions"] = len(questions)
    (config.RESULTS_DIR / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    plot(summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
