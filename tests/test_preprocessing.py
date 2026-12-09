from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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


def _heavy_tailed_schema() -> DatasetSchema:
    return DatasetSchema(
        name="tail",
        features=(FeatureSpec(name="amount", kind=FeatureKind.CONTINUOUS, decimal_places=2),),
        constraints=(),
    )


def test_tail_knots_resolve_the_outer_quantile_bins() -> None:
    """The uniform grid's last bin is one linear segment from the 255/256 quantile
    to the maximum. On a heavy tail that segment is enormous, and every generated
    value landing in it was spread evenly across it -- on the credit-card ``Amount``
    column, 2.2% of generated rows were interpolated between 1,641 and 25,691 and the
    column's standard deviation came out 9.8x too large. Dyadic tail knots make the
    fitted CDF follow the empirical tail instead."""

    generator = np.random.default_rng(3)
    amount = np.round(np.exp(generator.normal(3.0, 1.5, size=20_000)), 2)
    amount[-1] = 250_000.0  # one outlier maximum, far beyond the rest of the tail
    frame = pd.DataFrame({"amount": amount})
    schema = _heavy_tailed_schema()

    uniform = TabularPreprocessor(schema, tail_knots=False).fit(frame)
    dense = TabularPreprocessor(schema).fit(frame)
    uniform_knots = uniform.encoded_quantile_knots("amount")
    dense_knots = dense.encoded_quantile_knots("amount")

    # Ranks 1, 2, 4, ..., 64 from each end are finer than 1/256 for 20,000 rows. The
    # upper tail has no ties, so every level survives; the rounded lower tail may
    # merge a level into a tie, which is the existing "lowest quantile" rule.
    expected = TabularPreprocessor.tail_probabilities(len(frame), 1 / 256) * 2.0 - 1.0
    assert len(expected) == 14
    upper_levels = expected[expected > 0]
    assert np.all(np.isin(np.round(upper_levels, 12), np.round(dense_knots, 12)))
    assert len(uniform_knots) + len(upper_levels) <= len(dense_knots) <= len(uniform_knots) + len(expected)
    assert np.all(np.diff(dense_knots) > 0)
    assert dense_knots[0] == -1.0 and dense_knots[-1] == 1.0

    # The interior of the encoded axis is untouched; only the outer grid step moves.
    encoded_uniform = uniform.transform(frame).values[:, 0]
    encoded_dense = dense.transform(frame).values[:, 0]
    interior = np.abs(encoded_uniform) < 1.0 - 2.0 / 256.0
    np.testing.assert_allclose(encoded_dense[interior], encoded_uniform[interior], atol=1e-6)
    assert np.abs(encoded_dense - encoded_uniform).max() <= 2.0 / 256.0 + 1e-6
    # Order is preserved exactly.
    order = np.argsort(amount, kind="stable")
    assert np.all(np.diff(encoded_dense[order]) >= 0)

    # A code two thirds of the way through the top bin (probability 1 - 1/768) used
    # to decode two thirds of the way to the outlier; it now decodes onto the
    # empirical tail, between the 1 - 1/512 and 1 - 1/1024 quantiles.
    code = EncodedTable(
        np.array([[1.0 - 2.0 / 256.0 / 3.0]], dtype=np.float32),
        np.array([[int(ValueState.OBSERVED)]]),
        ("amount",),
    )
    smeared = float(uniform.inverse_transform(code)["amount"][0])
    faithful = float(dense.inverse_transform(code)["amount"][0])
    top_bin_start = np.quantile(amount, 255 / 256)
    assert smeared > top_bin_start + (250_000.0 - top_bin_start) / 2
    assert np.quantile(amount, 1.0 - 1.0 / 512.0) < faithful < np.quantile(amount, 1.0 - 1.0 / 1024.0)

    # Round trip still reproduces the training data. Encoded values are stored in
    # float32, and a tail bin is now as narrow as 1e-4 on the encoded axis, so the
    # extreme rows carry a relative error of order 1e-5 -- the price of resolving
    # them at all.
    restored = dense.inverse_transform(dense.transform(frame))["amount"].to_numpy(dtype=float)
    np.testing.assert_allclose(restored, amount, rtol=1e-4, atol=0.01)


def test_tail_knots_flag_survives_serialization_and_defaults_off_for_old_payloads() -> None:
    frame = pd.DataFrame({"amount": np.linspace(0.0, 100.0, 1_000)})
    schema = _heavy_tailed_schema()
    dense = TabularPreprocessor(schema).fit(frame)
    payload = dense.to_state_dict()
    assert payload["tail_knots"] is True
    reloaded = TabularPreprocessor.from_state_dict(payload)
    assert reloaded.tail_knots is True
    np.testing.assert_array_equal(
        reloaded.encoded_quantile_knots("amount"), dense.encoded_quantile_knots("amount")
    )
    # A checkpoint written before the flag existed keeps its stored grid and reports
    # the behaviour it was fitted with.
    payload.pop("tail_knots")
    legacy = TabularPreprocessor.from_state_dict(payload)
    assert legacy.tail_knots is False
    np.testing.assert_array_equal(
        legacy.encoded_quantile_knots("amount"), dense.encoded_quantile_knots("amount")
    )


def test_tail_probabilities_respect_the_grid_and_the_resolution_floor() -> None:
    # Too few rows for any level finer than the grid: nothing is added.
    assert TabularPreprocessor.tail_probabilities(200, 1 / 256).size == 0
    assert TabularPreprocessor.tail_probabilities(0, 1 / 256).size == 0
    # Every level is strictly inside the outer grid step, symmetric, and dyadic.
    levels = TabularPreprocessor.tail_probabilities(26_049, 1 / 256)
    lower = np.sort(levels[levels < 0.5])
    assert np.allclose(lower * 26_049, [1, 2, 4, 8, 16, 32, 64])
    assert np.allclose(np.sort(1.0 - levels[levels > 0.5]), lower)
    assert lower.max() < 1 / 256
    # On a sample large enough that rank 1 is below the resolution floor the finest
    # level moves inward instead of producing a bin the head cannot represent.
    huge = TabularPreprocessor.tail_probabilities(3_000_000, 1 / 256)
    assert huge.min() >= TabularPreprocessor.MINIMUM_TAIL_STEP
    assert round(huge.min() * 3_000_000) == 8


def _hours_like_frame() -> pd.DataFrame:
    """Adult ``hours-per-week`` geometry: heavy isolated ties with rare neighbours."""

    generator = np.random.default_rng(11)
    values = np.concatenate([
        np.full(4_600, 40), np.full(900, 50), np.full(550, 45), np.full(420, 60),
        np.full(10, 51), np.full(25, 52), np.full(20, 46), np.full(8, 61),
        generator.integers(1, 100, size=3_000),
    ])
    return pd.DataFrame({"hours": values})


def _count_schema() -> DatasetSchema:
    return DatasetSchema(name="hours", features=(FeatureSpec(name="hours", kind=FeatureKind.COUNT),),
                         constraints=())


def test_atom_runs_decode_the_whole_tie_run_to_the_tie() -> None:
    """Legacy knots keep only the first knot of a tie, so the tie's encoded run
    interpolates toward the next distinct value: on run 20260923-171525 Adult's 50
    hours came out at 3.2% (real 9.1%) while 51 hours (real 0.09%) reached 5.0%.
    Atom runs make the run decode to the tie and encode the tie at its centre."""

    frame = _hours_like_frame()
    schema = _count_schema()
    legacy = TabularPreprocessor(schema).fit(frame)
    atoms = TabularPreprocessor(schema, atom_runs=True).fit(frame)
    hours = frame["hours"].to_numpy()
    for tie in (40, 45, 50, 60):
        share = float(np.mean(hours == tie))
        below, above = float(np.mean(hours < tie)), float(np.mean(hours <= tie))
        lower, upper = atoms.encoded_atom_runs("hours")
        run = np.flatnonzero(np.isclose(lower, 2 * below - 1))
        assert run.size == 1 and upper[run[0]] == pytest.approx(2 * above - 1)
        # Uniform codes across the tie's own probability run -- what a perfect model
        # of the marginal produces -- decode to the tie only with atom runs.
        codes = np.linspace(2 * below - 1, 2 * above - 1, 1_001)[1:-1].astype(np.float32)
        table = EncodedTable(codes[:, None], np.full((codes.size, 1), int(ValueState.OBSERVED), dtype=np.int64), ("hours",))
        assert np.all(atoms.inverse_transform(table)["hours"].to_numpy() == tie)
        legacy_hits = float(np.mean(legacy.inverse_transform(table)["hours"].to_numpy() == tie))
        assert legacy_hits < 0.6, (tie, legacy_hits, share)
        encoded = float(atoms.transform(pd.DataFrame({"hours": [tie]})).values[0, 0])
        assert encoded == pytest.approx((2 * below - 1 + 2 * above - 1) / 2, abs=1e-6)
    restored = atoms.inverse_transform(atoms.transform(frame))["hours"].to_numpy()
    np.testing.assert_array_equal(restored, hours)


def test_atom_runs_leave_columns_without_heavy_ties_bit_identical() -> None:
    generator = np.random.default_rng(5)
    frame = pd.DataFrame({"amount": np.round(generator.lognormal(3.0, 1.0, 20_000), 2)})
    schema = _heavy_tailed_schema()
    legacy = TabularPreprocessor(schema).fit(frame)
    atoms = TabularPreprocessor(schema, atom_runs=True).fit(frame)
    np.testing.assert_array_equal(
        legacy.numeric_transform_knots("amount")[0], atoms.numeric_transform_knots("amount")[0]
    )
    np.testing.assert_array_equal(
        legacy.encoded_quantile_knots("amount"), atoms.encoded_quantile_knots("amount")
    )
    assert atoms.encoded_atom_runs("amount")[0].size == 0
    np.testing.assert_array_equal(atoms.transform(frame).values, legacy.transform(frame).values)


def test_adjacent_atom_runs_form_a_monotone_step() -> None:
    """A small count column is all ties: consecutive runs meet, the inverse is a step
    and the forward map stays monotone, including for unseen values in between."""

    frame = pd.DataFrame({"n": np.repeat([1, 2, 3, 5, 8], [400, 250, 150, 120, 80])})
    schema = DatasetSchema("n", (FeatureSpec("n", FeatureKind.COUNT),), ())
    prep = TabularPreprocessor(schema, atom_runs=True).fit(frame)
    lower, upper = prep.encoded_atom_runs("n")
    np.testing.assert_allclose(lower, [-1.0, -0.2, 0.3, 0.6, 0.84], atol=2e-6)
    np.testing.assert_allclose(upper, [-0.2, 0.3, 0.6, 0.84, 1.0], atol=1e-12)
    assert np.all(lower[1:] > upper[:-1])
    assert np.all(lower[1:] - upper[:-1] <= TabularPreprocessor.ATOM_STEP_GAP + 1e-12)
    grid = np.linspace(0.0, 9.0, 1_801)
    encoded = prep.transform(pd.DataFrame({"n": grid})).values[:, 0]
    assert np.all(np.diff(encoded) >= 0)
    codes = np.linspace(-1.0, 1.0, 2_001).astype(np.float32)
    decoded = prep.inverse_transform(
        EncodedTable(codes[:, None], np.full((codes.size, 1), int(ValueState.OBSERVED), dtype=np.int64), ("n",))
    )["n"].to_numpy()
    assert np.all(np.diff(decoded) >= 0)
    for value, low, high in zip([1, 2, 3, 5, 8], lower, upper):
        inside = (codes > low + 1e-4) & (codes < high - 1e-4)
        assert np.all(decoded[inside] == value)
        assert np.mean(decoded == value) == pytest.approx((high - low) / 2, abs=2e-3)


def test_atom_runs_flag_serializes_and_old_payloads_load_unchanged() -> None:
    frame = _hours_like_frame()
    schema = _count_schema()
    atoms = TabularPreprocessor(schema, atom_runs=True).fit(frame)
    payload = atoms.to_state_dict()
    assert payload["atom_runs"] is True
    reloaded = TabularPreprocessor.from_state_dict(payload)
    assert reloaded.atom_runs is True
    np.testing.assert_array_equal(reloaded.transform(frame).values, atoms.transform(frame).values)
    for left, right in zip(reloaded.encoded_atom_runs("hours"), atoms.encoded_atom_runs("hours")):
        np.testing.assert_array_equal(left, right)
    # A payload written before atom runs existed has strictly increasing knots, no
    # runs, and transforms exactly as it always did.
    legacy = TabularPreprocessor(schema).fit(frame)
    old_payload = legacy.to_state_dict()
    old_payload.pop("atom_runs")
    old = TabularPreprocessor.from_state_dict(old_payload)
    assert old.atom_runs is False
    assert old.encoded_atom_runs("hours")[0].size == 0
    np.testing.assert_array_equal(old.transform(frame).values, legacy.transform(frame).values)


def test_atom_runs_tolerate_degenerate_columns() -> None:
    """A single observed value must not reach the atom path (grid step 1/0), and a
    constant column whose legacy +-1e-6 knots collapse in float64 stays atom-free,
    encoding exactly as before."""

    schema = DatasetSchema("x", (FeatureSpec("x", FeatureKind.CONTINUOUS, nullable=True),), ())
    single = pd.DataFrame({"x": [np.nan] * 9 + [3.0]})
    fitted = TabularPreprocessor(schema, atom_runs=True).fit(single)
    legacy = TabularPreprocessor(schema).fit(single)
    np.testing.assert_array_equal(fitted.transform(single).values, legacy.transform(single).values)

    large = pd.DataFrame({"x": np.full(50, 1.7e12)})
    probe = pd.DataFrame({"x": [1.7e12 - 1.0, 1.7e12, 1.7e12 + 1.0]})
    for atom_runs in (False, True):
        prep = TabularPreprocessor(schema, atom_runs=atom_runs).fit(large)
        assert prep.encoded_atom_runs("x")[0].size == 0
        encoded = prep.transform(probe).values[:, 0]
        expected = np.interp(probe["x"].to_numpy(), *prep.numeric_transform_knots("x"))
        np.testing.assert_array_equal(encoded, expected.astype(np.float32))
