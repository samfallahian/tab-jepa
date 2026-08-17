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


def test_derived_columns_are_rebuilt_from_their_source(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    assert preprocessor.derived_columns() == {"education-num": "education"}
    assert preprocessor.rejected_derived_columns() == {}

    corrupted = adult_frame.copy()
    corrupted.loc[[0, 2, 4], "education-num"] = 1

    rebuilt, counts = preprocessor.reconstruct_derived(corrupted)

    assert counts == {"education-num": 3}
    pd.testing.assert_series_equal(rebuilt["education-num"], adult_frame["education-num"])

    # A cell the caller marked immutable -- a condition value, or an observed cell
    # during imputation -- is left for the constraint pass to reconcile.
    protected = pd.DataFrame(
        False, index=corrupted.index, columns=adult_metadata.schema.column_names
    )
    protected["education-num"] = True

    kept, protected_counts = preprocessor.reconstruct_derived(corrupted, protected=protected)

    assert protected_counts == {"education-num": 0}
    pd.testing.assert_series_equal(kept["education-num"], corrupted["education-num"])


def test_derived_mapping_survives_serialization(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    reloaded = TabularPreprocessor.from_state_dict(preprocessor.to_state_dict())
    corrupted = adult_frame.copy()
    corrupted.loc[[1, 3], "education-num"] = 2

    rebuilt, counts = reloaded.reconstruct_derived(corrupted)

    assert counts == {"education-num": 2}
    pd.testing.assert_series_equal(rebuilt["education-num"], adult_frame["education-num"])


def test_a_derived_column_that_is_not_a_function_of_its_source_is_refused(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """Rebuilding a column the data does not support would destroy information."""

    inconsistent = adult_frame.copy()
    # Same education, two different education-num values.
    inconsistent.loc[0, "education-num"] = 3

    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(inconsistent)

    assert preprocessor.derived_columns() == {}
    assert set(preprocessor.rejected_derived_columns()) == {"education-num"}
    unchanged, counts = preprocessor.reconstruct_derived(inconsistent)
    assert counts == {}
    pd.testing.assert_frame_equal(unchanged, inconsistent)
