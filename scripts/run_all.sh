#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"

"$PYTHON" -m pip install -e . -r requirements.txt
"$PYTHON" scripts/download_data.py
"$PYTHON" scripts/audit_data.py
"$PYTHON" -m pytest -q
"$PYTHON" scripts/run_baseline.py --seeds 100
"$PYTHON" scripts/run_ablations.py
"$PYTHON" scripts/run_learned.py
"$PYTHON" scripts/run_analysis.py
"$PYTHON" scripts/run_validation.py
"$PYTHON" scripts/run_validation_v2.py
