# Interview notes: defending this project

Short answers to the questions interviewers usually ask about a RAG project.
Every number below comes from `results/benchmark.csv`, `results/per_question.csv` and `results/corpus_stats.json`.

## The numbers to remember
| | value |
|---|---|
| Corpus | 64 SEC 10-K filings, 31 companies, FY2015-FY2023, 10,757 pages, **7.86M tokens** (cl100k) |
| Eval set | 112 FinanceBench questions about 10-Ks, labelled with evidence pages by analysts |
| Baseline | fixed chunks + MiniLM: **Recall@5 0.415** |
| Best | recursive chunks + bge-small: **Recall@5 0.527** (+27% relative), MRR@5 0.388, hit-rate@5 0.58 |
| Hardest scope | across all 64 filings at once: best is page-aware + bge-small, **0.366** |
| Latency | retrieval p50 **19 ms**, p95 **31 ms** (query embedding on CPU + FAISS); FAISS alone ~1.4 ms filtered, ~6 ms over all 45,688 vectors |

## "Walk me through the pipeline."
1. **Ingest**: PyMuPDF reads each 10-K page by page. I clean the whitespace that PDF tables produce and keep `company`, `fiscal_year` and `page` with every page.
2. **Chunk**: three strategies (fixed / recursive / page-aware), all 1,000 characters.
3. **Embed**: fastembed runs ONNX models locally (MiniLM-L6-v2, bge-small-en-v1.5). Vectors are L2-normalised.
4. **Index**: FAISS `IndexFlatIP`, i.e. exact cosine search. A filing filter is an `IDSelectorRange` because each filing's chunks are contiguous.
5. **Generate**: the top-5 passages are numbered in the prompt, and the LLM (via LangChain) must cite them. Ollama or Groq keep it free.

## "How did you measure Recall@5? Where do labels come from?"
I didn't label anything myself. **FinanceBench** (Patronus AI, 2023) has 150 open-source questions written by financial analysts, each annotated with the evidence page(s). 112 are about 10-K filings.
A retrieved chunk counts as relevant if it comes from an evidence page. Recall@5 = the share of evidence pages that appear in the top 5, averaged over questions.
I report two scopes: *filing* (search restricted to the question's filing, as the app's sidebar does) and *all* (one search over all 64 filings).

## "What did you find?"
- **The embedding model mattered most.** bge-small beat MiniLM under every chunking strategy: 0.433 vs 0.415 (fixed), 0.527 vs 0.379 (recursive), 0.496 vs 0.263 (page-aware). bge-small is trained for retrieval with a query instruction prefix and reads 512 tokens, versus 256 for MiniLM. Numeric table chunks tokenize into many tokens, so MiniLM truncates more of each chunk.
- **Recursive splitting beat fixed windows by ~0.09 with bge-small** (0.527 vs 0.433). Breaking on paragraphs and lines keeps table rows and sentences whole, and the 150-character overlap rescues facts that sit on a boundary.
- **The contextual header helped only when searching across filings.** Page-aware + bge-small is best in the all-filings scope (0.366 vs 0.344), because the "3M | FY2018" header tells near-identical tables from different companies apart. Inside a single filing every chunk has the same company and year, so the header adds no signal. It is slightly worse there (0.496 vs 0.527), probably because chunks can no longer span a page break.
- **Page-aware + MiniLM was the worst config (0.263).** My hypothesis: the header uses part of MiniLM's 256-token budget, and for short end-of-page fragments the header dominates the vector, so many fragments look alike. I would verify this by benchmarking page-aware without the header. I haven't run that ablation, so I present it as a hypothesis.
- **By question type** (best config, filing scope): metrics questions over financial statements 0.69, novel questions 0.46, domain/judgement questions 0.38. Judgement questions ("is capex efficient?") need evidence spread over several pages, and that is where single-vector retrieval struggles.

## "Why FAISS IndexFlatIP and not HNSW/IVF?"
Scale. 45,688 × 384 floats is ~70 MB. Exact search takes ~1-6 ms on a laptop CPU. An approximate index would add recall loss and tuning (nlist, efSearch) for no visible speed gain. I'd switch to HNSW or IVF-PQ at millions of vectors.
For the hosted demo I store the vectors as float16 (half the size) and rebuild the flat index at startup in ~0.1 s. The top-5 pages are identical to the float32 index for 99.8% of test queries.

## "How is retrieval sub-second?"
Retrieval = query embedding (~10-20 ms, ONNX on CPU) + FAISS search (~1-6 ms). p95 is 31 ms. The LLM is the slow part (seconds), and the UI measures it separately.

## "What would you improve next?"
- **Hybrid search**: BM25 + dense with reciprocal rank fusion. Exact line items ("Purchases of PP&E") and numbers are where keyword search shines.
- **Re-ranking** the top 20 with a cross-encoder (e.g. bge-reranker).
- **Header ablation**: page-aware without the header, to confirm the MiniLM hypothesis.
- **Table-aware parsing** (pymupdf4llm / markdown tables) so rows stay intact.
- **Answer-level evaluation**: compare generated answers to FinanceBench's reference answers.
- **Query routing**: detect company and year in the question instead of using the sidebar filter.

## "What was hard?"
- PDF tables came out as one number per line with heavy padding, so they needed cleaning before chunking.
- Mapping chunks back to pages for the whole-document strategies: I track every page's start offset and use binary search (`bisect`).
- Keeping the evaluation honest: one fixed question set, the same corpus for every config, and one variable changed at a time.
- Compute: embedding ~127K chunks per model on a laptop CPU took ~4.5 hours for all 6 indexes, which is why the app ships a single compact index.

## Limitations (say these before they ask)
- Relevance is page-level, not span-level.
- 112 questions is small, so differences of a few hundredths are within noise. The bge-vs-MiniLM and recursive-vs-fixed gaps are larger than that.
- Absolute recall is moderate (0.53). FinanceBench is hard: questions are written in analyst language, and evidence often sits in tables.
