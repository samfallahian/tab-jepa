#!/usr/bin/env bash
# Start the TabJEPA Studio backend (port 8000) and the Vite dev server (port 5173).
# Uses the repository's .venv when present. Ctrl-C stops both.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$HERE/../.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$HERE/../.venv/bin/activate"
fi
(cd "$HERE/backend" && exec uvicorn tabjepa_studio.api:app --host 127.0.0.1 --port "${TABJEPA_STUDIO_PORT:-8000}") &
BACKEND=$!
trap 'kill "$BACKEND" 2>/dev/null || true' EXIT INT TERM
cd "$HERE/frontend"
[[ -d node_modules ]] || npm install
TABJEPA_API="http://127.0.0.1:${TABJEPA_STUDIO_PORT:-8000}" npm run dev
