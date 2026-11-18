# Interview notes: defending this project

Short answers to the questions interviewers usually ask about a RAG project.
Numbers come from `results/benchmark.csv` and `results/corpus_stats.json`.

## "Walk me through the pipeline."
1. **Ingest**: PyMuPDF reads each 10-K page by page. I clean the whitespace that PDF tables produce and keep `company`, `fiscal_year` and `page` with every page.
2. **Chunk**: three strategies (fixed / recursive / page-aware), all 1,000 characters.
3. **Embed**: fastembed runs the ONNX models locally (MiniLM-L6-v2, bge-small-en-v1.5). Vectors are L2-normalised.
4. **Index**: FAISS `IndexFlatIP`, i.e. exact cosine search. A filing filter is an `IDSelectorRange`.
5. **Generate**: the top-5 passages are numbered in the prompt, and the LLM (via LangChain) must cite them. Ollama or Groq keep it free.

## "How did you measure Recall@5? Where do labels come from?"
I didn't label anything myself. I used **FinanceBench** (Patronus AI, 2023): 150 open-source questions written by financial analysts, each annotated with the evidence page(s). 112 of them are about 10-K filings.
A retrieved chunk counts as relevant if it comes from an evidence page. Recall@5 = fraction of evidence pages that show up in the top 5, averaged over questions.
I also report MRR@5 and two scopes: searching inside the question's filing (what the UI does) and across all 64 filings.

## "Why did page-aware chunking win?"
- 10-K pages are natural units: one financial statement or one sub-section per page. Recursive chunks *inside* a page never mix two unrelated tables.
- The **contextual header** (`3M | Form 10-K | FY2018 | page 60`) puts the company and year into the vector. A cash-flow table chunk otherwise has no company name in it, so every company's cash-flow table looks the same.
- Fixed windows cut sentences and table rows in half and have no overlap, so facts on a boundary are lost.

## "Why bge-small over MiniLM?"
Both have 384 dimensions and are similar in size, but bge-small-en-v1.5 is trained specifically for retrieval (query/passage pairs, with a query instruction prefix), and its context is **512 tokens vs 256** for MiniLM. Numeric table chunks tokenize into many tokens, so MiniLM silently truncates part of many chunks.

## "Why FAISS IndexFlatIP and not HNSW/IVF?"
Scale. ~45K vectors × 384 dims is ~70 MB. Exact search takes single-digit milliseconds on a laptop CPU. An approximate index adds recall loss and tuning (nlist, efSearch) for no visible speed gain. I'd switch to HNSW or IVF-PQ at millions of vectors.

## "How is retrieval sub-second?"
Retrieval latency = query embedding (~10-30 ms on CPU, ONNX) + FAISS search (~1-10 ms). The LLM is the slow part (seconds), and it's measured separately in the UI.

## "What would you improve next?"
- **Hybrid search**: BM25 + dense, merged with reciprocal rank fusion. Exact numbers and line-item names ("Purchases of PP&E") are where keyword search shines.
- **Re-ranking** the top 20 with a cross-encoder (e.g. bge-reranker).
- **Table-aware parsing**: keep table rows intact (pymupdf4llm / markdown tables).
- **Answer-level evaluation**: compare generated answers to FinanceBench's reference answers (exact match for numbers, LLM-as-judge for text).
- Query routing: detect company + year in the question automatically instead of the sidebar filter.

## "What was hard?"
- PDF tables: each number came out on its own line with lots of padding. That needed cleaning before chunking.
- Mapping chunks back to pages for the whole-document strategies: I track the character offset of every page and use binary search (`bisect`) on chunk start/end offsets.
- Keeping the evaluation honest: one fixed question set, every config on the same corpus, and only one variable changed at a time.

## Limitations (say these before they ask)
- Recall is measured at page level, not span level.
- 112 questions is a small evaluation set, so ±0.04 differences are within noise.
- The filing filter is chosen in the UI. The "all filings" scope shows how much harder unfiltered retrieval is.
