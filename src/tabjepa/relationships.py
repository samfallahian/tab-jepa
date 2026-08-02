"""Training-split-only column relationship estimation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

from tabjepa.data.preprocessing import EncodedTable
from tabjepa.schema import DatasetSchema, FeatureKind, ValueState


def _correlation_ratio(categories: np.ndarray, measurements: np.ndarray) -> float:
    unique = np.unique(categories)
    if unique.size <= 1 or measurements.size <= 1:
        return 0.0
    overall = float(np.mean(measurements))
    numerator = 0.0
    denominator = float(np.sum((measurements - overall) ** 2))
    if denominator <= 1e-12:
        return 0.0
    for category in unique:
        group = measurements[categories == category]
        if group.size:
            numerator += group.size * float((np.mean(group) - overall) ** 2)
    return float(np.sqrt(max(numerator, 0.0) / denominator))


def learn_relationship_matrix(
    encoded: EncodedTable,
    schema: DatasetSchema,
    top_k: int = 5,
) -> np.ndarray:
    """Estimate a symmetric sparse mixed-type relationship matrix."""

    column_count = len(schema.features)
    dense = np.eye(column_count, dtype=np.float32)
    observed_state = int(ValueState.OBSERVED)
    discrete_kinds = {FeatureKind.CATEGORICAL, FeatureKind.ORDINAL, FeatureKind.BOOLEAN}
    for left in range(column_count):
        for right in range(left + 1, column_count):
            valid = (encoded.states[:, left] == observed_state) & (
                encoded.states[:, right] == observed_state
            )
            x = encoded.values[valid, left]
            y = encoded.values[valid, right]
            if x.size < 3:
                score = 0.0
            else:
                left_discrete = schema.features[left].kind in discrete_kinds
                right_discrete = schema.features[right].kind in discrete_kinds
                if left_discrete and right_discrete:
                    score = float(normalized_mutual_info_score(x.astype(int), y.astype(int)))
                elif left_discrete:
                    score = _correlation_ratio(x.astype(int), y)
                elif right_discrete:
                    score = _correlation_ratio(y.astype(int), x)
                else:
                    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
                        score = 0.0
                    else:
                        corr = np.corrcoef(x, y)[0, 1]
                        score = 0.0 if not np.isfinite(corr) else abs(float(corr))
            dense[left, right] = dense[right, left] = score

    for left, left_feature in enumerate(schema.features):
        left_groups = set(left_feature.relationship_groups)
        for right, right_feature in enumerate(schema.features):
            if left != right and left_groups.intersection(right_feature.relationship_groups):
                dense[left, right] = max(dense[left, right], 0.25)

    sparse = np.eye(column_count, dtype=np.float32)
    keep = max(0, min(top_k, column_count - 1))
    if keep:
        for row in range(column_count):
            indices = np.argsort(dense[row])[-(keep + 1) :]
            sparse[row, indices] = dense[row, indices]
        sparse = np.maximum(sparse, sparse.T)
    return sparse
