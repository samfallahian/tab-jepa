from __future__ import annotations

import numpy as np
import pandas as pd

from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureSpec, ValueState


def test_preprocessing_round_trip_and_serialization(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    restored = preprocessor.inverse_transform(encoded)
    assert encoded.values.shape == (len(adult_frame), len(adult_frame.columns))
    assert restored.loc[0, "education"] == "Bachelors"
    assert restored.loc[0, "age"] == 39
    assert pd.isna(restored.loc[4, "workclass"])

    reloaded = TabularPreprocessor.from_state_dict(preprocessor.to_state_dict())
    reencoded = reloaded.transform(adult_frame)
    np.testing.assert_allclose(encoded.values, reencoded.values)
    np.testing.assert_array_equal(encoded.states, reencoded.states)


def test_unseen_category_is_unknown_not_missing(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    changed = adult_frame.iloc[[0]].copy()
    changed.loc[:, "workclass"] = "A-new-workclass"
    encoded = preprocessor.transform(changed)
    column = preprocessor.schema.column_names.index("workclass")
    assert encoded.states[0, column] == int(ValueState.UNKNOWN)
    assert encoded.values[0, column] == preprocessor.UNKNOWN_ID


def test_high_cardinality_vocabulary_is_reversible() -> None:
    categories = [f"merchant-{index}" for index in range(30)]
    schema = DatasetSchema(
        "high-cardinality-test",
        (
            FeatureSpec(
                "merchant",
                FeatureKind.CATEGORICAL,
                high_cardinality_threshold=5,
            ),
        ),
    )
    frame = pd.DataFrame({"merchant": categories})
    preprocessor = TabularPreprocessor(schema).fit(frame)
    encoded = preprocessor.transform(frame)
    restored = preprocessor.inverse_transform(encoded)
    assert restored["merchant"].tolist() == categories
