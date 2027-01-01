"""Shared benchmark names and unconditional sample budgets."""

import json
from pathlib import Path

ROWS = {
    "adult": 5_000,
    "california_housing": 5_000,
    "bank_marketing": 5_000,
    "online_shoppers": 5_000,
    "magic_gamma": 5_000,
    "heart_disease": 5_000,
    "creditcard_fraud": 50_000,
    "vega_weather": 5_000,
    "forest_fires": 5_000,
    "palmer_penguins": 5_000,
}

# Local datasets use the same recipes and sample budgets in both runners.
_local = Path(__file__).resolve().parents[2] / "configs" / "benchmarks.local.json"
if _local.is_file():
    ROWS.update(json.loads(_local.read_text(encoding="utf-8")))
