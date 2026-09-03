"""Vocabulary lookup must survive pandas respelling a column's values.

An int64 column cannot hold a null, so blanking a single cell upcasts the whole
column to float64 and every surviving ``0`` is read back as ``0.0``. When the
lookup was an exact ``str(value)`` dict hit, that made an ordinary CSV with one
missing value in an int-coded categorical column unusable: every *observed* cell
in the column encoded as ``UNKNOWN`` and ``synthesis.encode_imputation`` rejected
the request outright.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tabjepa.canonical import canonical_key
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureSpec, ValueState


def _int_coded_schema(categories: tuple[str, ...] = ("0", "1", "2", "3")) -> DatasetSchema:
    return DatasetSchema(
        name="int_coded",
        features=(
            FeatureSpec(name="value", kind=FeatureKind.COUNT),
            FeatureSpec(name="code", kind=FeatureKind.CATEGORICAL, categories=categories),
        ),
    )


def _fitted() -> tuple[TabularPreprocessor, pd.DataFrame]:
    frame = pd.DataFrame(
        {"value": [1, 2, 3, 4, 5, 6, 7, 8], "code": [0, 1, 2, 3, 0, 1, 2, 3]}
    )
    return TabularPreprocessor(_int_coded_schema()).fit(frame), frame


def test_int_coded_categorical_survives_the_float_upcast() -> None:
    preprocessor, frame = _fitted()
    assert preprocessor.categories("code") == ("0", "1", "2", "3")

    probe = frame.copy()
    probe.loc[0, "code"] = pd.NA
    # This is the whole point: one null respells every other value in the column.
    assert str(probe["code"].dtype) == "float64"

    states = preprocessor.transform(probe).states[:, 1]
    assert states[0] == int(ValueState.NATURAL_MISSING)
    # Every observed cell must still resolve. Before the canonical fallback all
    # seven read UNKNOWN.
    assert not (states[1:] == int(ValueState.UNKNOWN)).any()

    restored = preprocessor.inverse_transform(preprocessor.transform(probe))
    assert restored["code"].tolist()[1:] == ["1", "2", "3", "0", "1", "2", "3"]


def test_lookup_accepts_int_spelling_for_float_spelled_vocabulary() -> None:
    """The reverse direction, which is what ``metadata/heart_disease.yaml`` needs.

    ``thal`` declares ``["1.0", "2.0", "3.0"]`` precisely because the loader
    upcasts it. A caller supplying the natural ``3`` must still resolve.
    """

    schema = _int_coded_schema(categories=("1.0", "2.0", "3.0"))
    frame = pd.DataFrame({"value": [1, 2, 3], "code": [1.0, 2.0, 3.0]})
    preprocessor = TabularPreprocessor(schema).fit(frame)

    probe = pd.DataFrame({"value": [1, 2, 3], "code": ["1", "2", "3"]})
    states = preprocessor.transform(probe).states[:, 1]
    assert not (states == int(ValueState.UNKNOWN)).any()


def test_exact_spelling_wins_over_canonical_fallback() -> None:
    """An ambiguous vocabulary must not be silently collapsed."""

    schema = _int_coded_schema(categories=("1", "1.0", "2"))
    frame = pd.DataFrame({"value": [1, 2, 3], "code": ["1", "1.0", "2"]})
    preprocessor = TabularPreprocessor(schema).fit(frame)

    encoded = preprocessor.transform(frame)
    assert not (encoded.states[:, 1] == int(ValueState.UNKNOWN)).any()
    # "1" and "1.0" share a canonical key, so neither is reachable by fallback --
    # but both still resolve exactly, and to *different* ids.
    assert encoded.values[0, 1] != encoded.values[1, 1]
    restored = preprocessor.inverse_transform(encoded)
    assert restored["code"].tolist() == ["1", "1.0", "2"]


def test_genuinely_unknown_values_still_read_unknown() -> None:
    """The fallback must not turn the UNKNOWN state into dead code."""

    preprocessor, frame = _fitted()
    probe = frame.copy().astype({"code": object})
    probe.loc[0, "code"] = "not-a-category"
    probe.loc[1, "code"] = 99

    states = preprocessor.transform(probe).states[:, 1]
    assert states[0] == int(ValueState.UNKNOWN)
    assert states[1] == int(ValueState.UNKNOWN)
    assert not (states[2:] == int(ValueState.UNKNOWN)).any()


def test_canonical_index_survives_serialization() -> None:
    """Rebuilt from ``categories``, so checkpoints predating it also benefit."""

    preprocessor, frame = _fitted()
    reloaded = TabularPreprocessor.from_state_dict(preprocessor.to_state_dict())

    probe = frame.copy()
    probe.loc[0, "code"] = pd.NA
    before = preprocessor.transform(probe)
    after = reloaded.transform(probe)
    np.testing.assert_allclose(before.values, after.values)
    np.testing.assert_array_equal(before.states, after.states)
    assert not (after.states[1:, 1] == int(ValueState.UNKNOWN)).any()


def test_declared_frequencies_tolerate_respelling() -> None:
    """Frequencies feed the rare-target masking curriculum; 0.0 across the board
    would silently disable it."""

    schema = _int_coded_schema()
    frame = pd.DataFrame(
        {"value": [1, 2, 3, 4, 5], "code": [0.0, 0.0, 0.0, 1.0, np.nan]}
    )
    preprocessor = TabularPreprocessor(schema).fit(frame)
    frequencies = preprocessor.category_frequencies("code")
    assert frequencies[0] == 0.75
    assert frequencies[1] == 0.25
    assert sum(frequencies) > 0.0


def test_canonical_key_does_not_merge_distinct_text() -> None:
    assert canonical_key(13) == canonical_key("13") == canonical_key(13.0) == "13"
    assert canonical_key(" 13 ") == "13"
    assert canonical_key(1.5) == canonical_key("1.5")
    # Case is preserved: these are legitimately different categories.
    assert canonical_key("no") != canonical_key("No")
    assert canonical_key(None) == canonical_key(pd.NA) == ""
