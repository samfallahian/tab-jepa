"""TabJEPA-Flow package."""

from tabjepa.device import resolve_device
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureRole, FeatureSpec

__all__ = [
    "DatasetSchema",
    "FeatureKind",
    "FeatureRole",
    "FeatureSpec",
    "resolve_device",
]
__version__ = "0.1.0"
