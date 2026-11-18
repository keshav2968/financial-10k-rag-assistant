#!/usr/bin/env bash
# One-command reproduction on macOS/Linux: setup -> data -> 6 indexes -> benchmark -> README numbers -> tests.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
python -m scripts.download_data
python -m scripts.build_index --all
python -m scripts.benchmark
python -m scripts.update_readme
python -m pytest -q
echo "DONE - start the app with: streamlit run app.py"
