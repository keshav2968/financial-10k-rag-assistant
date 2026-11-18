"""Architecture walkthrough."""
import streamlit as st

from finrag import config
from finrag.ui import inject_css

st.set_page_config(page_title="How it works · 10-K RAG", page_icon="🧭", layout="wide")
inject_css()
st.markdown("<div class='hero'><h1>🧭 How it works</h1><p>Offline indexing once, then fast online answering.</p></div>",
            unsafe_allow_html=True)

st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#f4f6f9", color="#c9d2de", fontname="Helvetica", fontsize=11];
  edge [color="#7a8699"];
  subgraph cluster_off { label="Offline (scripts/build_index.py)"; fontname="Helvetica"; color="#dfe5ec";
    pdf [label="64 10-K PDFs\\n(FinanceBench)"]; parse [label="PyMuPDF\\npage text + metadata"];
    chunk [label="Chunking\\nfixed | recursive | page-aware"]; emb [label="Embeddings\\nMiniLM | bge-small"];
    faiss [label="FAISS IndexFlatIP\\n+ chunk table", fillcolor="#eaf1fe"];
    pdf -> parse -> chunk -> emb -> faiss; }
  subgraph cluster_on { label="Online (app.py)"; fontname="Helvetica"; color="#dfe5ec";
    q [label="User question\\n+ filing filter"]; qe [label="Embed query"]; search [label="Top-k search\\n(ID-range filter)"];
    prompt [label="Prompt with\\nnumbered passages"]; llm [label="LLM via LangChain\\nOllama | Groq | none"];
    ans [label="Answer + [n] citations\\n+ page sources", fillcolor="#eaf1fe"];
    q -> qe -> search -> prompt -> llm -> ans; }
  faiss -> search [style=dashed];
}
""")

st.markdown(f"""
### 1 · Ingestion
`finrag/ingest.py` extracts text page by page with PyMuPDF and cleans the whitespace that PDF tables leave behind.
Each page keeps its company, fiscal year and page number, which the citations and the evaluation both rely on.

### 2 · Chunking (`finrag/chunking.py`)
| strategy | what it does |
|---|---|
| `fixed` | {config.STRATEGY_DESCRIPTIONS['fixed']} |
| `recursive` | {config.STRATEGY_DESCRIPTIONS['recursive']} |
| `page_aware` | {config.STRATEGY_DESCRIPTIONS['page_aware']} |

### 3 · Embeddings (`finrag/embeddings.py`)
Free, local ONNX models through **fastembed** (no GPU, no API key): `all-MiniLM-L6-v2` and `bge-small-en-v1.5`, 384 dimensions each.
Vectors are L2-normalised so inner product = cosine similarity. OpenAI `text-embedding-3-small` can be switched in via config.

### 4 · Vector search (`finrag/index.py`)
An exact **FAISS `IndexFlatIP`**. Chunks are stored grouped by filing, so "search only 3M FY2018" is an `IDSelectorRange`
over a contiguous block of ids. No metadata database or second index is needed.

### 5 · Generation (`finrag/rag.py`, `finrag/llm.py`)
The top-k passages are numbered `[1]..[k]` in the prompt, and the model must answer only from them and cite the numbers.
The LLM is any LangChain chat model: **Ollama** (local, free), **Groq** (free tier) or OpenAI. With `none`, the app works in retrieval-only mode.
""")
