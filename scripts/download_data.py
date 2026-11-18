"""Download the FinanceBench questions + the 10-K PDFs they refer to.

Source: https://github.com/patronus-ai/financebench (open-source subset, CC-BY-NC-4.0).
Only the 64 annual reports (10-K) that have questions are downloaded (~140 MB).

    python -m scripts.download_data
"""
from __future__ import annotations

import sys
import time

import requests

from finrag import config
from finrag.ingest import tenk_doc_names


def fetch(url: str, dest) -> None:
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return
        except requests.RequestException as e:
            if attempt == 2:
                raise
            print(f"  retry {url}: {e}")
            time.sleep(2)


def main() -> None:
    config.DATA_DIR.mkdir(exist_ok=True)
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    for path in (config.QUESTIONS_PATH, config.DOC_INFO_PATH):
        if not path.exists():
            print(f"downloading {path.name}")
            fetch(f"{config.FINANCEBENCH_RAW}/data/{path.name}", path)

    docs = tenk_doc_names()
    print(f"{len(docs)} 10-K filings referenced by FinanceBench questions")
    for i, name in enumerate(docs, 1):
        dest = config.PDF_DIR / f"{name}.pdf"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        print(f"[{i}/{len(docs)}] {name}.pdf")
        fetch(f"{config.FINANCEBENCH_RAW}/pdfs/{name}.pdf", dest)
    print("done ->", config.PDF_DIR)


if __name__ == "__main__":
    sys.exit(main())
