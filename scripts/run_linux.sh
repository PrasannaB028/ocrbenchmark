#!/usr/bin/env bash
# Start the server + web UI on Linux/macOS from the repo root (after: python3.11 -m venv .venv && pip installs, see README)
#   bash scripts/run_linux.sh [workers] [port]
exec .venv/bin/python -m invoice_ocr serve --port "${2:-8000}" --workers "${1:-0}"
