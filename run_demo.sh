#!/usr/bin/env bash
# Volt Electronics Support - one-click local start (macOS / Linux). Creates the virtual environment on first run.
set -euo pipefail
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Python 3.11+ is required: https://www.python.org/downloads/"; exit 1; }
python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" || { echo "Python 3.11 or newer is required."; exit 1; }
[ -x .venv/bin/python ] || python3 -m venv .venv
echo "  Checking packages. The first start takes 3 to 6 minutes."
.venv/bin/python -m pip install --disable-pip-version-check --quiet --upgrade pip >/dev/null 2>&1 || true
.venv/bin/python -m pip install --disable-pip-version-check --quiet -r requirements.txt
.venv/bin/python -m pip install --disable-pip-version-check --quiet -r requirements-vector.txt \
  || echo "  Note: vector-search packages not installed; the app runs on TF-IDF retrieval."
[ -f .env ] || cp .env.example .env
exec .venv/bin/python scripts/start_app.py
