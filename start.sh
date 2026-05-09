#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PY="${PYTHON_BIN:-python3}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Error: '$PY' not found. Install Python 3 and retry."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment in .venv/"
  "$PY" -m venv .venv
fi

echo "Activating .venv/"
# shellcheck disable=SC1091
source ".venv/bin/activate"

echo "Upgrading pip"
python -m pip install --upgrade pip >/dev/null

echo "Installing runtime dependencies (requirements.txt)"
set +e
python -m pip install -r requirements.txt
PIP_RC=$?
set -e

if [ $PIP_RC -ne 0 ]; then
  echo
  echo "Dependency install failed."
  echo "If the failure mentions 'pyaudio' on macOS, run:"
  echo "  brew install portaudio"
  echo "  source .venv/bin/activate"
  echo "  python -m pip install pyaudio"
  echo
  exit $PIP_RC
fi

echo
echo "Starting AirCanvas..."
exec python "src/main.py"

