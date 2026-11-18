# data/

Generated locally and git-ignored.

| path | created by | contents |
|---|---|---|
| `financebench_*.jsonl` | `scripts/download_data.py` | FinanceBench questions + document metadata |
| `pdfs/` | `scripts/download_data.py` | 64 SEC 10-K PDFs (~140 MB) |
| `corpus/pages.parquet` | `scripts/build_index.py` | cleaned text, one row per PDF page |
| `indexes/<strategy>__<model>/` | `scripts/build_index.py` | `index.faiss`, `chunks.parquet`, `meta.json` |

FinanceBench (Patronus AI) is released under CC-BY-NC-4.0. The filings themselves are public SEC documents.
