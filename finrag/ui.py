"""Small shared helpers for the Streamlit pages (cached loaders + styling)."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from . import config
from .embeddings import Embedder
from .index import VectorIndex
from .ingest import load_questions

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero h1 {font-size: 2.0rem; margin-bottom: .2rem; letter-spacing: -.02em;}
.hero p {color: #4a5668; margin-top: 0; font-size: 1.02rem;}
.stat-row {display: flex; gap: .6rem; flex-wrap: wrap; margin: .6rem 0 1.2rem 0;}
.stat {background: #f4f6f9; border: 1px solid #e3e8ef; border-radius: 10px; padding: .55rem .9rem; min-width: 120px;}
.stat b {display: block; font-size: 1.15rem; color: #0f1b2d;}
.stat span {font-size: .78rem; color: #5b6878; text-transform: uppercase; letter-spacing: .04em;}
.src {border: 1px solid #e3e8ef; border-left: 4px solid #1f6feb; border-radius: 8px;
      padding: .6rem .8rem; margin-bottom: .55rem; background: #fbfcfe;}
.src .meta {font-size: .8rem; color: #4a5668; margin-bottom: .3rem;}
.src .meta b {color: #0f1b2d;}
.src pre {white-space: pre-wrap; font-size: .8rem; margin: 0; background: transparent; font-family: ui-monospace, Menlo, Consolas, monospace;}
.pill {display: inline-block; background: #eaf1fe; color: #1f4fb8; border-radius: 999px;
       padding: .1rem .6rem; font-size: .75rem; margin-right: .35rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def stat_row(items: list[tuple[str, str]]) -> None:
    html = "".join(f"<div class='stat'><b>{v}</b><span>{k}</span></div>" for k, v in items)
    st.markdown(f"<div class='stat-row'>{html}</div>", unsafe_allow_html=True)


def available_indexes() -> list[tuple[str, str]]:
    out = []
    for m in config.EMBEDDING_MODELS:
        for s in config.CHUNKING_STRATEGIES:
            if (config.index_path(s, m) / "index.faiss").exists():
                out.append((s, m))
    return out


@st.cache_resource(show_spinner="Loading FAISS index...")
def get_index(strategy: str, model_key: str) -> VectorIndex:
    return VectorIndex.load(config.index_path(strategy, model_key))


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder(model_key: str) -> Embedder:
    e = Embedder(model_key)
    e.embed_query("warm-up")
    return e


@st.cache_data
def get_questions() -> pd.DataFrame:
    try:
        return pd.DataFrame(load_questions(only_10k=True))
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data
def get_results() -> tuple[pd.DataFrame | None, dict | None, pd.DataFrame | None]:
    bench = config.RESULTS_DIR / "benchmark.csv"
    stats = config.RESULTS_DIR / "corpus_stats.json"
    perq = config.RESULTS_DIR / "per_question.csv"
    return (
        pd.read_csv(bench) if bench.exists() else None,
        json.loads(stats.read_text(encoding="utf-8")) if stats.exists() else None,
        pd.read_csv(perq) if perq.exists() else None,
    )


def fmt_tokens(n: int | None) -> str:
    if not n:
        return "-"
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"
