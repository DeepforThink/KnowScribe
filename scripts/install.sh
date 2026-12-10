#!/usr/bin/env bash
set -euo pipefail

echo "=== KnowScribe One-Command Setup ==="
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 (>=3.10) is required."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[1/4] Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
fi

echo "[2/4] Installing KnowScribe and dependencies..."
.venv/bin/pip install --upgrade pip >/dev/null
.venv/bin/pip install -e .

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  echo "[3/4] Creating .env from .env.example..."
  cp .env.example .env
fi

echo "[4/4] Running unit tests..."
.venv/bin/python -m unittest discover -s tests -q

echo ""
echo "Done! Launch KnowScribe Web Studio anytime with:"
echo "  source .venv/bin/activate && knowscribe serve"
echo "Then open http://127.0.0.1:8765 in your browser."
