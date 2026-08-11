"""TabJEPA-Flow package."""

from tabjepa.device import resolve_device
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureRole, FeatureSpec
from tabjepa.synthesis import encode_conditions, encode_imputation, impute, synthesize

__all__ = [
    "DatasetSchema",
    "FeatureKind",
    "FeatureRole",
    "FeatureSpec",
    "encode_conditions",
    "encode_imputation",
    "impute",
    "resolve_device",
    "synthesize",
]
__version__ = "0.1.0"
