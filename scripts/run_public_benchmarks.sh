#!/usr/bin/env bash
set -euo pipefail

usage="Usage: $0 OUTPUT_DIRECTORY TABSYN_CHECKOUT"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "$usage"
  exit 0
fi
if [[ "$#" -ne 2 ]]; then
  echo "$usage" >&2
  exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
out="$1"
tabsyn="$2"
[[ "$out" == /* ]] || out="$PWD/$out"
[[ "$tabsyn" == /* ]] || tabsyn="$PWD/$tabsyn"
if [[ ! -f "$tabsyn/process_dataset.py" || ! -f "$tabsyn/main.py" ]]; then
  echo "TabSyn checkout not found at $tabsyn" >&2
  exit 2
fi
if [[ -e "$out/tabjepa" || -e "$out/baselines" ]]; then
  echo "Choose an output directory without existing tabjepa or baselines results." >&2
  exit 2
fi

cd "$root"
datasets="vega_weather,forest_fires,palmer_penguins"
python_bin="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -z "${VIRTUAL_ENV:-}" && -x "$root/.venv/bin/python" ]]; then
  python_bin="$root/.venv/bin/python"
fi
export PYTHON="$python_bin"

"$python_bin" -m baselines.make_inputs --check --datasets "$datasets"
scripts/run_benchmarks.sh --datasets "$datasets" --out "$out/tabjepa"
"$python_bin" scripts/run_baselines.py --run "$out/tabjepa" --out "$out/baselines" \
  --models ctgan,tabularargn,tabsyn --tabsyn-root "$tabsyn"
