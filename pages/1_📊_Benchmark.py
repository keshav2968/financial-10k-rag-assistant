"""Benchmark results: 3 chunking strategies x 2 embedding models on FinanceBench."""
import pandas as pd
import plotly.express as px
import streamlit as st

from finrag import config
from finrag.ui import fmt_tokens, get_results, inject_css, stat_row

st.set_page_config(page_title="Benchmark · 10-K RAG", page_icon="📊", layout="wide")
inject_css()
st.markdown("<div class='hero'><h1>📊 Retrieval benchmark</h1>"
            "<p>FinanceBench 10-K questions · Recall@5 against labelled evidence pages</p></div>",
            unsafe_allow_html=True)

bench, stats, perq = get_results()
if bench is None:
    st.info("No results yet. Run `python -m scripts.benchmark` after `python -m scripts.build_index --all`.")
    st.stop()

base = bench[(bench.strategy == "fixed") & (bench.model == "minilm")].iloc[0]
best = bench.sort_values("recall@5_filing", ascending=False).iloc[0]
stat_row([
    ("questions", str(stats.get("n_questions", "-"))),
    ("filings", str(stats["filings"])),
    ("tokens indexed", fmt_tokens(stats.get("tokens_cl100k"))),
    ("baseline Recall@5", f"{base['recall@5_filing']:.2f}"),
    ("best Recall@5", f"{best['recall@5_filing']:.2f}"),
    ("p95 retrieval", f"{best['retrieval_ms_p95']:.0f} ms"),
])

scope = st.radio("Search scope", ["filing", "all"], horizontal=True,
                 format_func=lambda s: "Within the question's filing" if s == "filing" else "Across all 64 filings")
col = f"recall@5_{scope}"
fig = px.bar(bench, x="strategy", y=col, color="model", barmode="group", text=col,
             category_orders={"strategy": list(config.CHUNKING_STRATEGIES)},
             color_discrete_map={"minilm": "#9aa5b1", "bge-small": "#1f6feb"}, range_y=[0, 1],
             labels={col: "Recall@5", "strategy": "chunking strategy"})
fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
fig.update_layout(height=380, margin=dict(t=20, b=10), plot_bgcolor="white", legend_title_text="embedding")
st.plotly_chart(fig, use_container_width=True)

st.subheader("All configurations")
show = bench.rename(columns={
    "n_chunks": "chunks", "recall@5_filing": "Recall@5 (filing)", "mrr@5_filing": "MRR@5 (filing)",
    "recall@5_all": "Recall@5 (all)", "mrr@5_all": "MRR@5 (all)", "faiss_search_ms_p50": "FAISS ms p50",
    "retrieval_ms_p50": "retrieval ms p50", "retrieval_ms_p95": "retrieval ms p95", "retrieval_ms_max": "max ms"})
st.dataframe(show, hide_index=True, use_container_width=True)
st.caption("Retrieval latency = embed the query on CPU + FAISS search. "
           f"FAISS brute-force over every vector of all filings: p50 {stats.get('all_filings_search_ms_p50', '-')} ms.")

if perq is not None:
    st.subheader("Recall@5 by question type (best config)")
    sub = perq[(perq.strategy == best.strategy) & (perq.model == best.model)]
    by_type = sub.groupby("question_type")[["recall_filing", "recall_all"]].mean().round(2).reset_index()
    st.dataframe(by_type, hide_index=True)
    with st.expander("Per-question results"):
        st.dataframe(sub[["financebench_id", "doc_name", "question_type", "recall_filing", "rr_filing",
                          "gold_pages", "retrieved_pages"]], hide_index=True, use_container_width=True)

st.subheader("Method")
st.markdown("""
- **Dataset**: [FinanceBench](https://github.com/patronus-ai/financebench) open-source split, the 112 questions about 10-K filings.
  Each question is labelled with the page(s) of the filing that contain the answer.
- **Relevant chunk**: a retrieved chunk that comes from a labelled evidence page.
- **Recall@5**: share of evidence pages that appear in the top-5 chunks, averaged over questions.
- **Configs**: 3 chunking strategies × 2 free embedding models, all other settings fixed (1,000-char chunks, k=5, exact FAISS search).
""")
