"""TabJEPA-Flow package."""

from tabjepa.device import resolve_device
from tabjepa.evaluation import EvaluationReport, evaluate_data
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureRole, FeatureSpec
from tabjepa.synthesis import (
    CompletionResult,
    complete_rows,
    encode_conditions,
    encode_imputation,
    impute,
    synthesize,
)

__all__ = [
    "CompletionResult",
    "DatasetSchema",
    "EvaluationReport",
    "FeatureKind",
    "FeatureRole",
    "FeatureSpec",
    "complete_rows",
    "encode_conditions",
    "encode_imputation",
    "evaluate_data",
    "impute",
    "resolve_device",
    "synthesize",
]
__version__ = "0.1.0"
