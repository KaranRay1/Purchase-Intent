#!/usr/bin/env bash
# One-command start for macOS and Linux (Windows: start.bat). No dataset needed.
#
#   bash start.sh             set up (first run only) and open the dashboard
#   bash start.sh test        run the test suite
#   bash start.sh synthetic   run the whole pipeline on generated data (a few minutes)
#   bash start.sh data        download one month of the real REES46 data (~1.7 GB download)
#   bash start.sh store       open the live store website + API at http://localhost:8000
#
# The first run creates .venv and installs requirements.txt (about 5-10 minutes, ~2 GB).
# Later runs start straight away. Needs Python 3.10-3.13 (3.12 recommended).
set -euo pipefail
cd "$(dirname "$0")"

pick_python() {
  for c in python3.12 python3.11 python3.13 python3.10 python3 python; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
      echo "$c"; return 0
    fi
  done
  return 1
}

PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  BASE=$(pick_python) || { echo "Python 3.10-3.13 not found. Install Python 3.12 from https://www.python.org and run again."; exit 1; }
  echo "Creating .venv with $("$BASE" --version)..."
  "$BASE" -m venv .venv
fi

# install (again) only when requirements.txt changed since the last install
STAMP=.venv/.requirements.sha
SUM=$("$PY" -c 'import hashlib; print(hashlib.sha256(open("requirements.txt","rb").read()).hexdigest())')
if [ "$(cat "$STAMP" 2>/dev/null)" != "$SUM" ]; then
  echo "Installing packages (first run only, a few minutes)..."
  "$PY" -m pip install --upgrade pip -q
  "$PY" -m pip install -r requirements.txt
  echo "$SUM" > "$STAMP"
fi

# macOS: LightGBM needs an OpenMP runtime; borrow the one PyTorch ships if it is missing
if [ "$(uname)" = "Darwin" ] && ! "$PY" -c 'import lightgbm' >/dev/null 2>&1; then
  echo "Linking LightGBM to PyTorch's OpenMP runtime (macOS)..."
  PYTHON="$PY" bash scripts/fix_macos_lightgbm.sh
fi

case "${1:-dashboard}" in
  dashboard)
    echo "Opening the dashboard at http://localhost:8501  (Ctrl+C to stop)"
    exec "$PY" -m streamlit run app/main.py ;;
  test)
    exec "$PY" -m pytest -q ;;
  synthetic)
    PYTHON="$PY" exec bash scripts/try_synthetic.sh ;;
  data)
    exec "$PY" scripts/00_download_data.py --mode dev ;;
  store)
    echo "Opening the live store at http://localhost:8000  (live operations: /live, API docs: /docs; Ctrl+C to stop)"
    exec "$PY" -m uvicorn src.api.app:app --port 8000 ;;
  *)
    echo "Usage: bash start.sh [dashboard|test|synthetic|data|store]"; exit 2 ;;
esac
