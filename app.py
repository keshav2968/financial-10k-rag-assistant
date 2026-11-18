"""Financial 10-K RAG Assistant - Streamlit chat UI.

    streamlit run app.py
"""
from __future__ import annotations

import html
import os

import streamlit as st
from dotenv import load_dotenv

from finrag import config
from finrag.llm import PROVIDERS, default_provider, get_chat_model
from finrag.rag import RAGPipeline
from finrag.ui import (available_indexes, fmt_tokens, get_embedder, get_index, get_questions,
                       get_results, inject_css, stat_row)

load_dotenv()
st.set_page_config(page_title="10-K RAG Assistant", page_icon="📈", layout="wide")
inject_css()

bench, stats, _ = get_results()
indexes = available_indexes()

# ------------------------------------------------------------------ header
st.markdown(
    "<div class='hero'><h1>📈 Financial 10-K RAG Assistant</h1>"
    "<p>Ask questions about SEC annual reports. Answers are grounded in retrieved pages and cite them.</p></div>",
    unsafe_allow_html=True,
)
if stats:
    best = bench.sort_values("recall@5_filing", ascending=False).iloc[0] if bench is not None else None
    stat_row([
        ("10-K filings", str(stats["filings"])),
        ("companies", str(stats["companies"])),
        ("pages indexed", f"{stats['pages']:,}"),
        ("tokens", fmt_tokens(stats.get("tokens_cl100k"))),
        ("best Recall@5", f"{best['recall@5_filing']:.2f}" if best is not None else "-"),
        ("p50 retrieval", f"{best['retrieval_ms_p50']:.0f} ms" if best is not None else "-"),
    ])

if not indexes:
    st.warning("No index found yet. Build one first:")
    st.code("python -m scripts.download_data\npython -m scripts.build_index", language="bash")
    st.stop()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    labels = {f"{s} · {m}": (s, m) for s, m in indexes}
    default_label = f"{config.DEFAULT_STRATEGY} · {config.DEFAULT_MODEL}"
    choice = st.selectbox("Index (chunking · embeddings)", list(labels),
                          index=list(labels).index(default_label) if default_label in labels else 0)
    strategy, model_key = labels[choice]
    st.caption(config.STRATEGY_DESCRIPTIONS[strategy])

    index = get_index(strategy, model_key)
    chunks = index.chunks[["doc_name", "company", "fiscal_year"]].drop_duplicates()
    companies = ["All filings"] + sorted(chunks.company.unique())
    company = st.selectbox("Company", companies, index=companies.index("3M") if "3M" in companies else 0)
    doc_names = None
    if company != "All filings":
        years = sorted(chunks[chunks.company == company].fiscal_year.unique(), reverse=True)
        year = st.selectbox("Fiscal year", years)
        doc_names = [f"{company}_{year}_10K"] if f"{company}_{year}_10K" in index.doc_ranges else \
            chunks[(chunks.company == company) & (chunks.fiscal_year == year)].doc_name.tolist()
    top_k = st.slider("Passages to retrieve (k)", 3, 10, config.TOP_K)

    st.divider()
    st.subheader("Answer generator")
    providers = list(PROVIDERS)
    provider = st.selectbox("LLM provider", providers, index=providers.index(default_provider()),
                            help="ollama = free & local · groq = free API tier · none = retrieval only")
    llm_model = st.text_input("Model", value=os.getenv("LLM_MODEL", PROVIDERS[provider])) if provider != "none" else ""
    if provider == "groq" and not os.getenv("GROQ_API_KEY"):
        key = st.text_input("GROQ_API_KEY", type="password")
        if key:
            os.environ["GROQ_API_KEY"] = key
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []

# ------------------------------------------------------------------ pipeline
embedder = get_embedder(model_key)
try:
    llm = get_chat_model(provider, llm_model or None)
except Exception as e:  # noqa: BLE001 - missing key etc.
    st.sidebar.error(f"LLM unavailable: {e}")
    llm = None
rag = RAGPipeline(index, embedder, llm)


def render_sources(hits: list[dict]) -> None:
    for i, h in enumerate(hits, start=1):
        r = h["row"]
        snippet = html.escape(r["text"][:900]) + ("…" if len(r["text"]) > 900 else "")
        st.markdown(
            f"<div class='src'><div class='meta'><b>[{i}] {html.escape(r['company'])} · 10-K FY{r['fiscal_year']}"
            f" · page {int(r['page_start']) + 1}</b> &nbsp; cosine {h['score']:.3f}</div><pre>{snippet}</pre></div>",
            unsafe_allow_html=True,
        )


def render_meta(m: dict) -> None:
    pills = [f"retrieval {m['retrieval_ms']:.0f} ms", f"FAISS {m['search_ms']:.1f} ms", f"{m['k']} passages",
             m["scope"]]
    if m.get("gen_s") is not None:
        pills.append(f"generation {m['gen_s']:.1f} s")
    st.markdown("".join(f"<span class='pill'>{html.escape(p)}</span>" for p in pills), unsafe_allow_html=True)


# ------------------------------------------------------------------ example questions
questions = get_questions()
pending = None
if not questions.empty and doc_names:
    qs = questions[questions.doc_name.isin(doc_names)]
    if len(qs):
        with st.expander(f"💡 FinanceBench questions for this filing ({len(qs)})", expanded=False):
            for _, q in qs.iterrows():
                c1, c2 = st.columns([6, 1])
                c1.markdown(f"{q['question']}")
                if c2.button("Ask", key=q["financebench_id"]):
                    pending = (q["question"], q["answer"])

# ------------------------------------------------------------------ chat
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_meta(msg["meta"])
            if msg.get("gold"):
                st.caption(f"FinanceBench reference answer: {msg['gold']}")
            with st.expander("Sources", expanded=False):
                render_sources(msg["hits"])

typed = st.chat_input("e.g. What was 3M's capital expenditure in FY2018?")
question, gold = (typed, None) if typed else (pending if pending else (None, None))

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        r = rag.retrieve(question, top_k, doc_names)
        hits = [{"score": h.score, "row": h.row} for h in r.hits]
        meta = {"retrieval_ms": r.total_ms, "search_ms": r.search_ms, "k": top_k,
                "scope": doc_names[0].replace("_", " ") if doc_names else "all filings", "gen_s": None}
        if llm is None:
            answer = "**Retrieval-only mode** - here are the most relevant passages:"
            st.markdown(answer)
        else:
            import time

            t0 = time.perf_counter()
            try:
                answer = st.write_stream(rag.stream_answer(question, r.hits))
                meta["gen_s"] = time.perf_counter() - t0
            except Exception as e:  # noqa: BLE001 - e.g. Ollama not running
                answer = (f"⚠️ Could not reach the `{provider}` LLM ({type(e).__name__}). "
                          "Showing retrieved passages instead. Start Ollama (`ollama serve`) or pick another provider.")
                st.markdown(answer)
        render_meta(meta)
        if gold:
            st.caption(f"FinanceBench reference answer: {gold}")
        with st.expander("Sources", expanded=llm is None):
            render_sources(hits)
    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits, "meta": meta, "gold": gold})
