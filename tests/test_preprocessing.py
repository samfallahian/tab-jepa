from __future__ import annotations

import numpy as np
import pandas as pd

from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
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
    assert str(restored["fnlwgt"].dtype) == "Int64"
    assert str(restored["capital-gain"].dtype) == "Int64"
    assert str(restored["capital-loss"].dtype) == "Int64"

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


def test_transform_does_not_replace_numeric_nulls_in_the_input_frame(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    incomplete = adult_frame.copy()
    incomplete.loc[incomplete.index[0], "age"] = np.nan

    preprocessor.transform(incomplete)

    assert pd.isna(incomplete.loc[incomplete.index[0], "age"])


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


def test_continuous_output_precision_is_independent_of_feature_type() -> None:
    schema = DatasetSchema(
        "precision-test",
        (
            FeatureSpec("whole", FeatureKind.CONTINUOUS, decimal_places=0),
            FeatureSpec("cents", FeatureKind.CONTINUOUS, decimal_places=2),
            FeatureSpec("unrestricted", FeatureKind.CONTINUOUS),
        ),
    )
    training = pd.DataFrame(
        {
            "whole": [0.0, 10.0],
            "cents": [0.0, 10.0],
            "unrestricted": [0.0, 10.0],
        }
    )
    preprocessor = TabularPreprocessor(schema).fit(training)
    generated = EncodedTable(
        values=np.asarray([[0.12345, 0.12345, 0.12345]], dtype=np.float32),
        states=np.full((1, 3), int(ValueState.OBSERVED), dtype=np.int64),
        columns=tuple(schema.column_names),
    )
    restored = preprocessor.inverse_transform(generated)
    assert str(restored["whole"].dtype) == "Int64"
    assert restored.loc[0, "whole"] == 6
    assert restored.loc[0, "cents"] == 5.62
    assert restored.loc[0, "unrestricted"] != round(restored.loc[0, "unrestricted"], 2)
