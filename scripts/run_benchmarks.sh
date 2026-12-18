#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -z "${VIRTUAL_ENV:-}" && -x "$root/.venv/bin/python" ]]; then
  python_bin="$root/.venv/bin/python"
fi
exec "$python_bin" "$root/scripts/run_benchmarks.py" "$@"
