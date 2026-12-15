# 📈 Financial 10-K RAG Assistant

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://financial-10k-rag.streamlit.app)

**Live demo: https://financial-10k-rag.streamlit.app**

Ask questions about SEC annual reports and get answers that cite the exact page they came from.
A retrieval-augmented generation (RAG) pipeline over **64 SEC 10-K filings**, using **FAISS**, **free local embeddings**, **LangChain** and a **Streamlit** UI.
It includes a reproducible benchmark of **3 chunking strategies × 2 embedding models** on the public **FinanceBench** dataset.

> Runs entirely free: local ONNX embeddings (no GPU, no API key) and a local LLM via Ollama or Groq's free tier.

<!-- RESULTS:START -->
## Results at a glance

- **Corpus:** 64 SEC 10-K filings from 31 companies (FY2015-FY2023): 10,757 pages, **7.9M tokens** (OpenAI `cl100k_base`) indexed in FAISS.
- **Retrieval quality:** Recall@5 rose from **0.41** (fixed chunks + MiniLM) to **0.53** (recursive chunks + bge-small) on 112 FinanceBench questions, after benchmarking 3 chunking strategies x 2 embedding models.
- **Latency:** sub-second retrieval: p50 **19 ms**, p95 **31 ms** (query embedding on CPU + FAISS search). Exact FAISS search over every vector of all 64 filings (~46K) takes 5.89 ms (p50).

| Recall@5 (filing scope) | fixed | recursive | page-aware |
|---|---|---|---|
| `minilm` | 0.41 | 0.38 | 0.26 |
| `bge-small` | 0.43 | **0.53** | 0.50 |

![Recall@5 by chunking strategy and embedding model](results/recall_at_5.png)

<details><summary>All metrics (both search scopes)</summary>

| chunking | embedding | chunks | Recall@5 filing | MRR@5 filing | Recall@5 all | MRR@5 all | retrieval p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| fixed | minilm | 36,092 | 0.415 | 0.289 | 0.241 | 0.138 | 10 / 18 |
| recursive | minilm | 45,688 | 0.379 | 0.253 | 0.174 | 0.104 | 10 / 17 |
| page-aware | minilm | 45,702 | 0.263 | 0.140 | 0.156 | 0.076 | 10 / 17 |
| fixed | bge-small | 36,092 | 0.433 | 0.300 | 0.223 | 0.153 | 21 / 34 |
| recursive | bge-small | 45,688 | 0.527 | 0.388 | 0.344 | 0.240 | 19 / 31 |
| page-aware | bge-small | 45,702 | 0.496 | 0.369 | 0.366 | 0.234 | 20 / 31 |

*filing* = search restricted to the filing the question is about. *all* = one search across all filings. Per-question results: `results/per_question.csv`.
</details>
<!-- RESULTS:END -->

### What the benchmark showed
- **The embedding model mattered most:** bge-small beat MiniLM under every chunking strategy. It is trained for retrieval and reads 512 tokens vs 256, which matters for number-heavy table chunks.
- **Recursive splitting beat fixed windows** (0.527 vs 0.433 with bge-small): keeping rows and sentences whole, plus overlap, helps.
- **The contextual header helps only across filings:** page-aware is best when searching all 64 filings at once (0.366), where it separates look-alike tables from different companies. Inside one filing it adds nothing, so recursive is the app default.
- **Hardest questions:** analyst judgement questions (0.38) vs numeric financial-statement questions (0.69). See `docs/INTERVIEW_NOTES.md` for the full discussion.

---

## Contents
- [Why this project](#why-this-project)
- [Architecture](#architecture)
- [Benchmark: how retrieval was evaluated](#benchmark-how-retrieval-was-evaluated)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Project structure](#project-structure)
- [Design decisions](#design-decisions)
- [Limitations and next steps](#limitations-and-next-steps)

## Why this project
10-K filings are long (often 100-250 pages), dense with tables, and full of near-identical wording across companies and years.
Generic "chunk it and embed it" RAG often retrieves the right *kind* of table from the wrong company or year.
This project measures how much chunking and embedding choices actually matter, using labelled questions instead of guesswork.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline · scripts/build_index.py"]
        A[64 10-K PDFs<br/>FinanceBench] --> B[PyMuPDF<br/>page text + metadata]
        B --> C{Chunking<br/>fixed · recursive · page-aware}
        C --> D[Embeddings<br/>MiniLM · bge-small<br/>fastembed / ONNX]
        D --> E[(FAISS IndexFlatIP<br/>+ chunk table)]
    end
    subgraph Online["Online · app.py"]
        Q[Question +<br/>filing filter] --> QE[Embed query]
        QE --> S[Top-k search<br/>IDSelectorRange]
        E -.-> S
        S --> P[Prompt with<br/>numbered passages]
        P --> L[LLM via LangChain<br/>Ollama · Groq · none]
        L --> R[Answer with citations<br/>+ source pages]
    end
```

| Stage | File | What happens |
|---|---|---|
| Ingest | `finrag/ingest.py` | PyMuPDF extracts text per page and cleans PDF-table whitespace. Every page keeps company, fiscal year and page number. |
| Chunk | `finrag/chunking.py` | Three strategies (below), all 1,000 characters. Each chunk remembers which page(s) it came from. |
| Embed | `finrag/embeddings.py` | fastembed runs open-source models as ONNX on the CPU. Vectors are L2-normalised (inner product = cosine). |
| Index | `finrag/index.py` | FAISS `IndexFlatIP` (exact search). Chunks of one filing occupy a contiguous id range, so a filing filter is just an `IDSelectorRange`. |
| Generate | `finrag/rag.py`, `finrag/llm.py` | Top-k passages are numbered `[1]..[k]`. The LLM must answer only from them and cite the numbers. |

### The three chunking strategies

| Strategy | How it splits | Why include it |
|---|---|---|
| `fixed` | 1,000-char windows over the whole filing, no overlap | Naive baseline: cuts sentences and table rows anywhere |
| `recursive` | LangChain `RecursiveCharacterTextSplitter`, 1,000 chars, 150 overlap, breaks on paragraph → line → sentence → word | The common default |
| `page_aware` | Same splitter, but **inside each page** (chunks never span pages), plus a contextual header `3M \| Form 10-K \| FY2018 \| page 60` prepended before embedding | 10-K pages are natural units (one statement or section per page), and the header tells the embedding which company and year a table belongs to |

### The two embedding models (both free, 384-d)

| Key | Model | Max tokens | Notes |
|---|---|---|---|
| `minilm` | `sentence-transformers/all-MiniLM-L6-v2` | 256 | Popular general-purpose baseline |
| `bge-small` | `BAAI/bge-small-en-v1.5` | 512 | Trained for retrieval and uses a query instruction prefix |

`text-embedding-3-small` (OpenAI) is wired in as an optional third backend (`openai-small`) if you have an API key, but nothing requires it.

## Benchmark: how retrieval was evaluated

- **Questions**: the [FinanceBench](https://github.com/patronus-ai/financebench) open-source set (Islam et al., 2023, Patronus AI). These are 150 questions written by financial analysts; **112 are about 10-K filings**, spanning **64 filings** from 31 companies (FY2015-FY2023).
- **Ground truth**: every question is annotated with the page(s) of the filing that contain the answer. Nothing was labelled by hand for this project.
- **Relevant chunk**: a retrieved chunk that comes from an evidence page.
- **Recall@5**: fraction of evidence pages covered by the top-5 retrieved chunks, averaged over the questions. **MRR@5**: 1 / rank of the first relevant chunk.
- **Two search scopes**:
  - *filing*: the search is restricted to the filing the question is about. This is what the app does when you pick a company and year.
  - *all*: one search across all 64 filings, which is much harder because other companies' tables compete.
- **Latency**: query embedding on CPU + FAISS search, p50/p95 over all 112 questions.
- Only one variable changes between configurations. The corpus, chunk size (1,000 chars), k = 5 and exact search are the same everywhere.

Reproduce everything with:
```bash
python -m scripts.build_index --all   # 6 indexes (3 chunkers x 2 models)
python -m scripts.benchmark           # writes results/benchmark.csv, per_question.csv, corpus_stats.json, recall_at_5.png
```

## Quick start

**Requirements:** Python 3.10+, ~1.5 GB free disk, no GPU.

```bash
git clone https://github.com/keshav2968/financial-10k-rag-assistant.git
cd financial-10k-rag-assistant
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m scripts.download_data       # FinanceBench questions + 64 10-K PDFs (~140 MB)
python -m scripts.build_index         # default index: recursive + bge-small (~1 hour on a laptop CPU)
streamlit run app.py
```

**LLM for the answers (pick one, all free):**
- **Ollama (local):** install from [ollama.com](https://ollama.com), then `ollama pull llama3.2:3b`. This is the default provider.
- **Groq (free API tier):** get a key at [console.groq.com](https://console.groq.com/keys), then copy `.env.example` to `.env` and set `GROQ_API_KEY=...` (or paste the key in the sidebar).
- **None:** pick `none` in the sidebar for retrieval-only mode, which shows the top passages with page citations.

> **Skip the hour:** if `data/indexes` is missing, the app falls back to the compact copy of the best index committed in `deploy/`, so `streamlit run app.py` works right after `pip install`. Example questions work too; you only need `download_data` + `build_index` to rebuild or benchmark.

Run the tests (offline, about 1 s): `python -m pytest -q`

**Reproduce the whole benchmark in one go:** double-click `run_all.bat` on Windows, or run `./run_all.sh` on macOS/Linux.
It installs the requirements, downloads the data, builds all 6 indexes, runs the benchmark and writes the measured numbers into this README (log: `logs/run_all.log`).

## Using the app

- **Sidebar:** choose the index (chunking · embedding), the company and fiscal year to search (or *All filings*), k, and the LLM provider.
- **💡 FinanceBench questions:** one-click example questions for the selected filing. The reference answer is shown under the response so you can check it.
- **Each answer** shows latency pills (retrieval ms, FAISS ms, generation s) and expandable source cards with company, year, page and cosine score.
- **📊 Benchmark page:** interactive version of the results, per-question-type breakdown, per-question explorer.
- **🧭 How it works page:** architecture walkthrough.

## Project structure

```
financial-10k-rag-assistant/
├── app.py                     # Streamlit chat UI (entry point)
├── pages/
│   ├── 1_📊_Benchmark.py       # results dashboard
│   └── 2_🧭_How_it_works.py    # architecture page
├── finrag/                    # the library: one file per pipeline stage
│   ├── config.py              # paths, models, chunk sizes, defaults
│   ├── ingest.py              # PDF -> clean page table
│   ├── chunking.py            # fixed / recursive / page_aware
│   ├── embeddings.py          # fastembed (free) or OpenAI via LangChain
│   ├── index.py               # FAISS build / save / load / filtered search
│   ├── evaluation.py          # Recall@k, MRR
│   ├── rag.py                 # retrieve -> prompt -> answer
│   ├── llm.py                 # Ollama / Groq / OpenAI chat models
│   └── ui.py                  # cached loaders + styling for Streamlit
├── scripts/
│   ├── download_data.py       # fetch FinanceBench + PDFs
│   ├── build_index.py         # parse -> chunk -> embed -> index
│   ├── benchmark.py           # 3x2 grid evaluation -> results/
│   ├── update_readme.py       # writes measured numbers into this README
│   └── export_deploy_index.py # best index -> deploy/ (float16, ~44 MB)
├── results/                   # committed benchmark outputs
├── deploy/                    # compact best index (float16) + questions for the hosted demo
├── tests/                     # pytest, runs offline with a fake embedder
└── docs/INTERVIEW_NOTES.md    # design Q&A
```

## Deployment
The [live demo](https://financial-10k-rag.streamlit.app) runs on **Streamlit Community Cloud** (free) straight from this repo: main file `app.py`, Python 3.12.
- It serves the compact `deploy/` index: float16 vectors with the flat FAISS index rebuilt at startup. Its top-5 pages match the float32 index for 99.8% of test queries.
- With no LLM key configured, the demo runs in **retrieval-only mode** and shows the cited passages. To get generated answers, add `GROQ_API_KEY = "..."` (free at console.groq.com) under the app's *Settings → Secrets*. Visitors can also paste their own key in the sidebar.

## Design decisions

- **Exact FAISS search (`IndexFlatIP`) instead of HNSW/IVF.** At ~45K vectors, brute force takes milliseconds and has perfect recall. Approximate indexes only pay off at millions of vectors.
- **One index, filtered by id range.** The chunks of each filing are stored contiguously, so restricting a search to "3M FY2018" is an `IDSelectorRange`. There is no per-filing index and no external metadata store.
- **fastembed (ONNX) instead of sentence-transformers.** It gives the same models without a ~2 GB PyTorch install and is fast on a laptop CPU.
- **Page-level metadata end to end.** It powers both the UI citations and the evaluation.
- **LangChain only where it helps** (text splitters, prompt template, swappable chat models). Retrieval is plain FAISS, so every step is visible and testable.

## Limitations and next steps
- Relevance is judged at **page level**: a chunk from the right page counts even if the exact sentence is in a neighbouring chunk.
- 112 questions is a small test set, so differences of a few points are within noise.
- Next steps: hybrid BM25 + dense retrieval with reciprocal rank fusion, a cross-encoder re-ranker, table-aware parsing, answer-level evaluation against FinanceBench reference answers, and automatic company/year detection from the question.

## Data and licence
- Filings and questions come from [FinanceBench](https://github.com/patronus-ai/financebench) (CC-BY-NC-4.0). The 10-Ks are public SEC documents. Data is downloaded by script, not committed.
- Code: MIT (see `LICENSE`).
