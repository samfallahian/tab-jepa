from __future__ import annotations

import numpy as np
import pandas as pd

from tabjepa.constraints import ConstraintEngine
from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.relationships import learn_relationship_matrix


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
