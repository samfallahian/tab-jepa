from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabjepa.constraints import ConstraintEngine, ConstraintViolationError
from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.relationships import learn_relationship_matrix
from tabjepa.schema import (
    ConstraintSpec,
    DatasetSchema,
    FeatureKind,
    FeatureSpec,
    ValueState,
)


def test_relationship_matrix_is_symmetric_and_sparse(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    encoded = TabularPreprocessor(schema).fit(adult_frame).transform(adult_frame)
    matrix = learn_relationship_matrix(encoded, schema, top_k=2)
    assert matrix.shape == (len(schema.features), len(schema.features))
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(np.diag(matrix), 1.0)


def test_adult_constraints_repair_derived_and_conditional_values(
    adult_frame: pd.DataFrame,
    adult_metadata: DatasetMetadata,
) -> None:
    invalid = adult_frame.iloc[[0, 6]].copy()
    invalid.loc[invalid.index[0], "education-num"] = 1
    invalid.loc[invalid.index[1], "occupation"] = "Sales"
    repaired, report = ConstraintEngine(adult_metadata.schema).validate_and_repair(invalid)
    assert repaired.iloc[0]["education-num"] == 13
    assert pd.isna(repaired.iloc[1]["occupation"])
    assert report.violations_before_repair["education_matches_education_num"] == 1
    assert report.violations_before_repair["never_worked_has_no_occupation"] == 1
    assert report.violations_after_repair["education_matches_education_num"] == 0
    assert report.violations_after_repair["never_worked_has_no_occupation"] == 0
    assert report.is_valid


def test_constraint_repairs_do_not_overwrite_condition_columns(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    invalid = adult_frame.iloc[[0]].copy()
    invalid.loc[:, "education-num"] = 1

    repaired, report = ConstraintEngine(adult_metadata.schema).validate_and_repair(
        invalid, immutable_columns={"education-num"}
    )

    assert repaired.loc[repaired.index[0], "education-num"] == 1
    assert report.violations_before_repair["education_matches_education_num"] == 1


def test_constraint_repairs_respect_per_cell_imputation_context(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    invalid = adult_frame.iloc[[0, 1]].copy().reset_index(drop=True)
    invalid.loc[:, "education-num"] = 1
    immutable_cells = pd.DataFrame(
        True, index=invalid.index, columns=adult_metadata.schema.column_names
    )
    immutable_cells.loc[1, "education-num"] = False

    repaired, _ = ConstraintEngine(adult_metadata.schema).validate_and_repair(
        invalid, immutable_cells=immutable_cells
    )

    assert repaired.loc[0, "education-num"] == 1
    assert repaired.loc[1, "education-num"] == 13


def test_hard_constraint_validation_fails_closed_when_context_cannot_be_changed(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    invalid = adult_frame.iloc[[0]].copy()
    invalid.loc[:, "education-num"] = 1

    with pytest.raises(ConstraintViolationError) as captured:
        ConstraintEngine(adult_metadata.schema).validate_and_repair(
            invalid,
            immutable_columns={"education", "education-num"},
            reject_unresolved=True,
        )

    assert captured.value.report.unresolved_hard_violations == {
        "education_matches_education_num": 1
    }


def test_adult_observed_context_is_converted_to_decoder_support_restrictions(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    engine = ConstraintEngine(adult_metadata.schema)
    # Build per-cell context directly because a null in a condition dataframe is an
    # explicit natural-missing condition, not an unspecified cell.
    full = pd.DataFrame(
        {name: pd.Series([pd.NA] * 3) for name in adult_metadata.schema.column_names}
    )
    context_mask = np.zeros((3, len(adult_metadata.schema.features)), dtype=np.bool_)
    observed = (
        ("workclass", "Never-worked"),
        ("occupation", "Adm-clerical"),
        ("education", "Bachelors"),
    )
    for row, (name, value) in enumerate(observed):
        full.loc[row, name] = value
        context_mask[row, adult_metadata.schema.column_names.index(name)] = True
    encoded = preprocessor.transform(full)
    encoded.values[~context_mask] = 0.0
    encoded.states[~context_mask] = int(ValueState.ARTIFICIAL_MASK)

    support = engine.encoded_support(encoded, context_mask, preprocessor)
    occupation = adult_metadata.schema.column_names.index("occupation")
    workclass = adult_metadata.schema.column_names.index("workclass")
    never_worked_id = (
        preprocessor.categories("workclass").index("Never-worked")
        + preprocessor.CATEGORY_OFFSET
    )

    assert support.mask[0, occupation]
    assert support.states[0, occupation] == int(ValueState.NATURAL_MISSING)
    assert not support.categorical_allowed[workclass][1, never_worked_id]
    supported = preprocessor.inverse_transform(
        EncodedTable(support.values, support.states, encoded.columns)
    )
    assert supported.loc[2, "education-num"] == 13


def test_constraint_support_is_schema_driven_for_a_non_adult_dataset() -> None:
    schema = DatasetSchema(
        name="generic-support",
        features=(
            FeatureSpec(
                "status", FeatureKind.CATEGORICAL, categories=("active", "inactive")
            ),
            FeatureSpec("detail", FeatureKind.CATEGORICAL, nullable=True),
            FeatureSpec(
                "tier", FeatureKind.ORDINAL, categories=("bronze", "gold")
            ),
            FeatureSpec("tier_code", FeatureKind.COUNT, lower=1, upper=2),
        ),
        constraints=(
            ConstraintSpec(
                "inactive_has_no_detail",
                "conditional_missing",
                {"if": {"column": "status", "equals": "inactive"}, "target": "detail"},
            ),
            ConstraintSpec(
                "tier_matches_code",
                "derived_mapping",
                {"source": "tier", "target": "tier_code", "mapping": {"bronze": 1, "gold": 2}},
            ),
        ),
    )
    training = pd.DataFrame(
        {
            "status": ["active", "inactive"],
            "detail": ["present", pd.NA],
            "tier": ["bronze", "gold"],
            "tier_code": [1, 2],
        }
    )
    preprocessor = TabularPreprocessor(schema).fit(training)
    partial = pd.DataFrame(
        {
            "status": ["inactive", pd.NA],
            "detail": [pd.NA, pd.NA],
            "tier": [pd.NA, "gold"],
            "tier_code": [pd.NA, pd.NA],
        }
    )
    context_mask = partial.notna().to_numpy(dtype=np.bool_)
    encoded = preprocessor.transform(partial)
    encoded.values[~context_mask] = 0.0
    encoded.states[~context_mask] = int(ValueState.ARTIFICIAL_MASK)

    support = ConstraintEngine(schema).encoded_support(
        encoded, context_mask, preprocessor
    )
    completed_support = preprocessor.inverse_transform(
        EncodedTable(support.values, support.states, encoded.columns)
    )

    assert pd.isna(completed_support.loc[0, "detail"])
    assert support.mask[0, schema.column_names.index("detail")]
    assert completed_support.loc[1, "tier_code"] == 2


def test_derived_mapping_comparison_survives_a_dtype_mismatch(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """A mapped column that upcasts to float must not read as mismatched everywhere.

    ``Series.map`` returns ``int64`` only when every source value maps. One null source
    cell -- an ``education`` cell being imputed, say -- upcasts the result to
    ``float64``, and the old ``astype(str)`` comparison then read ``"13.0"`` against the
    ``Int64`` column's ``"13"`` for *every* row.
    """

    frame = adult_frame.iloc[:4].copy()
    frame["education-num"] = pd.array(frame["education-num"], dtype="Int64")
    frame.loc[frame.index[0], "education"] = pd.NA
    engine = ConstraintEngine(adult_metadata.schema)

    masks = engine.violation_masks(frame)

    # Rows 1-3 are consistent; the null source row cannot be checked either way.
    assert int(masks["education_matches_education_num"].sum()) == 0


def test_out_of_vocabulary_categories_are_caught_for_learned_vocabularies(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """``occupation`` declares no categories, so only the fitted vocabulary knows them."""

    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    without_vocabulary = ConstraintEngine(adult_metadata.schema)
    with_vocabulary = ConstraintEngine(adult_metadata.schema, preprocessor)
    frame = adult_frame.iloc[:2].copy()
    frame.loc[frame.index[0], "occupation"] = "Astronaut"

    assert "occupation_support" not in without_vocabulary.violation_masks(frame)
    masks = with_vocabulary.violation_masks(frame)
    assert int(masks["occupation_support"].sum()) == 1
    assert "occupation_support" in with_vocabulary.hard_constraint_names()


def test_reverse_repair_only_writes_a_value_in_the_fitted_vocabulary() -> None:
    """A mapping *key* is not necessarily a value the model can produce.

    The reverse branch repairs an immutable target by moving its source. It used to
    write ``candidates[0]`` unchecked, and because ``violation_masks`` emitted no
    support check for a learned vocabulary, the result passed
    ``reject_unresolved=True`` and reached the output CSV -- a category the model has
    never seen, reported as a clean repair.
    """

    schema = DatasetSchema(
        name="toy",
        features=(
            FeatureSpec(name="code", kind=FeatureKind.CATEGORICAL),
            FeatureSpec(name="value", kind=FeatureKind.COUNT, lower=0, upper=100),
        ),
        constraints=(
            ConstraintSpec(
                name="value_follows_code",
                kind="derived_mapping",
                parameters={
                    "source": "code",
                    "target": "value",
                    "mapping": {"a": 1, "b": 2, "z": 26},
                },
            ),
        ),
    )
    # "z" is in the mapping but never observed, so it is not in the fitted vocabulary.
    preprocessor = TabularPreprocessor(schema).fit(
        pd.DataFrame({"code": ["a", "b", "a", "b"], "value": [1, 2, 1, 2]})
    )
    assert preprocessor.categories("code") == ("a", "b")
    frame = pd.DataFrame({"code": ["a"], "value": pd.array([26], dtype="Int64")})

    repaired, report = ConstraintEngine(schema, preprocessor).validate_and_repair(
        frame.copy(), immutable_columns={"value"}, reject_unresolved=False
    )

    assert repaired["code"].tolist() == ["a"]
    assert report.unresolved_hard_violations == {"value_follows_code": 1}

    # Without a fitted vocabulary there is nothing to validate against, which is the
    # behaviour every caller had before: "z" is written and reported as resolved.
    unguarded, unguarded_report = ConstraintEngine(schema).validate_and_repair(
        frame.copy(), immutable_columns={"value"}, reject_unresolved=False
    )
    assert unguarded["code"].tolist() == ["z"]
    assert not unguarded_report.unresolved_hard_violations


def test_violations_before_repair_are_measured_before_the_repair(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """Two entries used to be overwritten with post-repair counts, so `repairs` lied."""

    frame = adult_frame.iloc[:4].copy()
    frame["education-num"] = pd.array([1, 1, 1, 1], dtype="Int64")
    engine = ConstraintEngine(adult_metadata.schema)

    repaired, report = engine.validate_and_repair(frame)

    assert report.violations_before_repair["education_matches_education_num"] == 4
    assert report.violations_after_repair["education_matches_education_num"] == 0
    assert report.repairs["education_matches_education_num"] == 4
    assert repaired["education-num"].tolist() == adult_frame["education-num"].tolist()[:4]


def _paid_schema(exclusive: bool) -> DatasetSchema:
    """ """

    parameters: dict[str, object] = {
        "source": "paid_flag",
        "target": "paid",
        "mapping": {"NO": 0},
    }
    if exclusive:
        parameters["exclusive"] = True
    return DatasetSchema(
        name="toy_paid",
        features=(
            FeatureSpec(
                name="paid_flag", kind=FeatureKind.BOOLEAN, categories=("NO", "YES")
            ),
            FeatureSpec(name="paid", kind=FeatureKind.CONTINUOUS, lower=0, decimal_places=2),
        ),
        constraints=(
            ConstraintSpec(
                name="unpaid_has_zero",
                kind="derived_mapping",
                parameters=parameters,
            ),
        ),
    )


def test_exclusive_mapping_flags_a_reserved_target_beside_another_source() -> None:
    frame = pd.DataFrame(
        {
            "paid_flag": ["NO", "YES", "YES", "NO", "YES", pd.NA],
            "paid": [0.0, 0.0, 512.3, 10.0, np.nan, 0.0],
        }
    )

    partial = ConstraintEngine(_paid_schema(False)).violation_masks(frame)
    exclusive = ConstraintEngine(_paid_schema(True)).violation_masks(frame)
    name = "unpaid_has_zero"

    # Forward rule only: NO beside 10.0 breaks it; YES beside 0.0 is invisible.
    assert partial[name].tolist() == [False, False, False, True, False, False]
    # Exclusive adds YES/0.0. Missing cells carry no claim either way.
    assert exclusive[name].tolist() == [False, True, False, True, False, False]


def test_exclusive_violation_survives_repair_so_the_row_is_redrawn() -> None:
    """Repair writes the target from the source; it must not invent an amount for YES
    or flip the flag (which would distort the flag's marginal), so the row stays a
    hard violation and rejection sampling redraws it."""

    engine = ConstraintEngine(_paid_schema(True))
    frame = pd.DataFrame({"paid_flag": ["YES", "NO", "YES"], "paid": [0.0, 37.0, 9.5]})

    repaired, report = engine.validate_and_repair(frame)

    assert repaired["paid_flag"].tolist() == ["YES", "NO", "YES"]
    assert repaired["paid"].tolist() == [0.0, 0.0, 9.5]
    failing = engine.hard_violation_rows(engine.violation_masks(repaired), len(repaired))
    assert failing.tolist() == [True, False, False]
    assert report.unresolved_hard_violations == {"unpaid_has_zero": 1}
    with pytest.raises(ConstraintViolationError):
        engine.validate_and_repair(frame, reject_unresolved=True)


def test_exclusive_must_be_a_real_boolean(tmp_path) -> None:
    from tabjepa.data.metadata import MetadataError, load_metadata

    text = """
metadata_version: 1
dataset: {name: toy}
columns:
  - {name: flag, type: boolean, categories: ["NO", "YES"]}
  - {name: paid, type: continuous}
constraints:
  - name: rule
    type: derived_mapping
    source: flag
    target: paid
    exclusive: EXCLUSIVE_VALUE
    mapping: {"NO": 0}
"""
    good = tmp_path / "good.yaml"
    good.write_text(text.replace("EXCLUSIVE_VALUE", "true"))
    assert load_metadata(good).schema.constraints[0].parameters["exclusive"] is True
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("EXCLUSIVE_VALUE", '"false"'))
    with pytest.raises(MetadataError, match="exclusive"):
        load_metadata(bad)
