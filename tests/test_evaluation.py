from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabjepa.evaluation import evaluate_data, target_associations, zero_rate_mae
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureRole, FeatureSpec


def test_target_errors_expose_lost_signal_with_identical_marginals(evaluation_schema):
    real = pd.DataFrame(
        {
            "value": [0, 0, 1, 1] * 10,
            "group": ["a", "b", "a", "b"] * 10,
            "outcome": ["no", "no", "yes", "yes"] * 10,
        }
    )
    candidate = real.assign(outcome=["no", "yes", "yes", "no"] * 10)
    report = evaluate_data(real, candidate, evaluation_schema, detection_repeats=1)
    assert report.aggregate["univariate_fidelity"] == 1
    target = report.associations["target"]
    assert target["mean_absolute_error"] == pytest.approx(0.5)
    assert target["largest_errors"][0] == {
        "predictor": "value",
        "real": 1.0,
        "synthetic": 0.0,
        "absolute_error": 1.0,
    }
    override = evaluate_data(
        real, candidate, evaluation_schema, target="group", detection_repeats=1
    )
    assert override.associations["target"]["mean_absolute_error"] == 0
    assert override.aggregate == report.aggregate


def test_diagnostics_handle_empty_predictor_sets_and_exclude_dates():
    single = {"column_order": ["y"], "real_matrix": [[1]], "candidate_matrix": [[1]]}
    assert target_associations(single, "y") == {
        "column": "y",
        "mean_absolute_error": None,
        "largest_errors": [],
    }
    columns = [{"kind": "date"}, {"kind": "boolean"}]
    assert zero_rate_mae(columns) is None
    columns.extend(
        [
            {"kind": "count", "real_zero_rate": 0.25, "candidate_zero_rate": 0.75},
            {"kind": "continuous", "real_zero_rate": 0.25, "candidate_zero_rate": 0.0},
        ]
    )
    assert zero_rate_mae(columns) == 0.375


def test_numeric_report_exposes_exact_zeros_and_tails_without_counting_missing():
    from tabjepa.evaluation import _evaluate_column

    feature = FeatureSpec("n", FeatureKind.CONTINUOUS, nullable=True)
    result = _evaluate_column(pd.Series([0., 0., 1., np.nan]),
                              pd.Series([0., 1e-10, 3., np.nan]), feature)
    assert result['real_zero_rate'] == .5
    assert result['candidate_zero_rate'] == .25
    assert result['real_missing_rate'] == result['candidate_missing_rate'] == .25
    assert result['real_p99'] == pytest.approx(.98)
    assert result['candidate_p99'] == pytest.approx(2.94)
    missing = _evaluate_column(pd.Series([np.nan]), pd.Series([np.nan]), feature)
    assert missing['real_zero_rate'] == missing['candidate_zero_rate'] == 0
    assert missing['real_p99'] is missing['candidate_p99'] is None


@pytest.fixture
def evaluation_schema() -> DatasetSchema:
    return DatasetSchema(
        name="evaluation_fixture",
        features=(
            FeatureSpec("value", FeatureKind.CONTINUOUS, nullable=True),
            FeatureSpec(
                "group",
                FeatureKind.CATEGORICAL,
                categories=("a", "b"),
            ),
            FeatureSpec(
                "outcome",
                FeatureKind.BOOLEAN,
                role=FeatureRole.TARGET,
                categories=("no", "yes"),
            ),
        ),
    )


@pytest.fixture
def evaluation_frame() -> pd.DataFrame:
    rng = np.random.default_rng(12)
    values = rng.normal(size=160)
    groups = np.where(values > 0, "a", "b")
    outcomes = np.where(values + rng.normal(scale=0.4, size=len(values)) > 0, "yes", "no")
    frame = pd.DataFrame({"value": values, "group": groups, "outcome": outcomes})
    frame.loc[[3, 19, 77], "value"] = np.nan
    return frame


def test_identical_data_has_perfect_fidelity_and_associations(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    report = evaluate_data(evaluation_frame, evaluation_frame.copy(), evaluation_schema)

    assert report.aggregate["univariate_fidelity"] == pytest.approx(1.0)
    assert report.aggregate["association_fidelity"] == pytest.approx(1.0)
    assert report.aggregate["constraint_validity"] == pytest.approx(1.0)
    assert all(column["quality_score"] == pytest.approx(1.0) for column in report.columns)
    assert report.utility is not None
    assert report.utility["status"] == "ok"
    assert report.privacy["exact_match_rate"] == pytest.approx(1.0)


def test_shifted_data_reduces_column_and_association_fidelity(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    shifted = evaluation_frame.copy()
    shifted["value"] = shifted["value"] + 8
    shifted["group"] = "a"

    report = evaluate_data(evaluation_frame, shifted, evaluation_schema)
    by_column = {item["column"]: item for item in report.columns}

    assert by_column["value"]["quality_score"] < 0.5
    assert by_column["group"]["quality_score"] < 0.8
    assert report.aggregate["association_fidelity"] < 1.0
    assert report.detection["status"] == "ok"
    assert report.detection["roc_auc"] > 0.8


def test_tail_diagnostics_see_what_the_ks_statistic_cannot(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    """A synthetic column that reproduces the real quantiles everywhere except that
    it stretches its top 1% tenfold scores nearly perfect KS -- and a std ratio and
    outer-bin mass ratio far from one. Run 20260917 credit-card had exactly this."""

    rng = np.random.default_rng(5)
    real = evaluation_frame.copy()
    real["value"] = np.exp(rng.normal(size=len(real)))
    candidate = real.copy()
    top = candidate["value"] > candidate["value"].quantile(0.99)
    candidate.loc[top, "value"] = candidate.loc[top, "value"] * 10.0

    report = evaluate_data(real, candidate, evaluation_schema)
    value = {item["column"]: item for item in report.columns}["value"]

    assert value["statistic"] < 0.05  # KS barely moves
    assert value["std_ratio"] > 2.0
    assert value["candidate_p99"] > 3.0 * value["real_p99"]
    assert value["outer_bin_mass_ratio"] >= 1.0
    assert report.detection["status"] == "ok"
    assert "roc_auc_boosted" in report.detection
    assert 0.0 <= report.detection["roc_auc_boosted"] <= 1.0
    # The boosted detector is a report field only; aggregates are unchanged in form.
    assert set(report.aggregate) == {
        "univariate_fidelity", "association_fidelity", "detection_quality",
        "constraint_validity", "overall_quality", "overall_quality_resampled",
    }

    identical = evaluate_data(real, real.copy(), evaluation_schema)
    same = {item["column"]: item for item in identical.columns}["value"]
    assert same["std_ratio"] == pytest.approx(1.0)
    assert same["outer_bin_mass_ratio"] == pytest.approx(1.0)


def test_imputation_metrics_only_score_originally_missing_cells(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    real = evaluation_frame.iloc[:20].copy().reset_index(drop=True)
    real["value"] = np.arange(20, dtype=float)
    incomplete = real.copy()
    incomplete.loc[[2, 7], "value"] = np.nan
    incomplete.loc[[5, 8], "group"] = pd.NA
    completed = real.copy()
    completed.loc[2, "value"] = 3.0
    completed.loc[7, "value"] = 10.0
    completed.loc[5, "group"] = "b" if real.loc[5, "group"] == "a" else "a"

    report = evaluate_data(
        real,
        completed,
        evaluation_schema,
        incomplete=incomplete,
    )

    assert report.imputation is not None
    assert report.imputation["requested_cells"] == 4
    assert report.imputation["altered_observed_cells"] == 0
    columns = {item["column"]: item for item in report.imputation["columns"]}
    assert columns["value"]["rmse"] == pytest.approx(np.sqrt(5.0))
    assert columns["group"]["score"] == pytest.approx(0.5)


def test_evaluation_rejects_missing_schema_columns(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    with pytest.raises(ValueError, match="missing schema columns"):
        evaluate_data(evaluation_frame, evaluation_frame.drop(columns="group"), evaluation_schema)


def test_invalid_candidate_numeric_is_reported_as_a_schema_violation(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    candidate = evaluation_frame.copy()
    candidate["value"] = candidate["value"].astype(object)
    candidate.loc[0, "value"] = "not-a-number"

    report = evaluate_data(evaluation_frame, candidate, evaluation_schema)

    assert report.constraints["violation_counts"]["value_numeric_parse"] == 1
    assert report.constraints["rows_with_any_violation"] == 1


def test_regression_target_runs_train_on_candidate_utility() -> None:
    schema = DatasetSchema(
        name="regression_fixture",
        features=(
            FeatureSpec("value", FeatureKind.CONTINUOUS),
            FeatureSpec("group", FeatureKind.CATEGORICAL, categories=("a", "b")),
            FeatureSpec(
                "target",
                FeatureKind.CONTINUOUS,
                role=FeatureRole.TARGET,
            ),
        ),
    )
    values = np.linspace(-2, 2, 120)
    frame = pd.DataFrame(
        {
            "value": values,
            "group": np.where(values > 0, "a", "b"),
            "target": 3 * values + 1,
        }
    )

    report = evaluate_data(frame, frame.copy(), schema)

    assert report.utility is not None
    assert report.utility["status"] == "ok"
    assert report.utility["task"] == "regression"
    assert report.utility["candidate_train_r2"] > 0.99


def test_classification_report_exposes_minority_counts_and_recall(evaluation_frame, evaluation_schema):
    candidate = pd.concat([evaluation_frame[evaluation_frame.outcome == 'no'],
                           evaluation_frame[evaluation_frame.outcome == 'yes'].head(1)])
    utility = evaluate_data(evaluation_frame, candidate, evaluation_schema).utility
    assert utility['candidate_target_counts']['yes'] == 1
    assert utility['real_target_counts']['yes'] > 1
    assert sum(x['test_support'] for x in utility['per_class'].values()) == utility['test_rows']
    assert 0 <= utility['per_class']['yes']['candidate_recall'] <= 1
    prevalence = utility['target_prevalence']['yes']
    assert prevalence['candidate_rate'] == pytest.approx(1 / len(candidate))
    assert prevalence['candidate_to_real_ratio'] == pytest.approx(
        (1 / len(candidate)) / (utility['real_target_counts']['yes'] / len(evaluation_frame))
    )


def test_prevalence_survives_class_collapse_and_handles_absent_reference_class(
    evaluation_frame, evaluation_schema,
):
    only_no = evaluation_frame[evaluation_frame.outcome == 'no']
    collapsed = evaluate_data(evaluation_frame, only_no, evaluation_schema).utility
    assert collapsed['status'] == 'skipped'
    assert collapsed['target_prevalence']['yes']['candidate_to_real_ratio'] == 0
    introduced = evaluate_data(only_no, evaluation_frame, evaluation_schema).utility
    assert introduced['status'] == 'skipped'
    assert introduced['target_prevalence']['yes']['real_rate'] == 0
    assert introduced['target_prevalence']['yes']['candidate_to_real_ratio'] is None


def test_imputation_scoring_compares_int_coded_discrete_values_canonically() -> None:
    """An imputed ordinal label read back as 500.0 must match the integer 500."""

    from tabjepa.evaluation import _evaluate_imputation, _normalize_frame

    schema = DatasetSchema(
        name="toy",
        features=(
            FeatureSpec(name="level", kind=FeatureKind.ORDINAL, categories=("500", "1000")),
            FeatureSpec(name="x", kind=FeatureKind.CONTINUOUS),
        ),
        constraints=(),
    )
    real = pd.DataFrame({"level": [1000, 500, 1000], "x": [1.0, 2.0, 3.0]})
    incomplete = pd.DataFrame({"level": [1000.0, np.nan, 1000.0], "x": [1.0, 2.0, np.nan]})
    candidate = pd.DataFrame({"level": [1000.0, 500.0, 1000.0], "x": [1.0, 2.0, 2.5]})

    def normalized(frame: pd.DataFrame) -> pd.DataFrame:
        return _normalize_frame(frame, schema, "frame")

    report = _evaluate_imputation(
        normalized(real), normalized(candidate), normalized(incomplete), schema
    )

    assert report["mean_categorical_accuracy"] == 1.0
    assert report["altered_observed_cells"] == 0


def test_detection_repeats_add_a_mean_and_spread_without_moving_the_headline(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    """The headline AUC is one draw of candidate rows. Repeats report how much that
    draw moves and build a second overall score from the mean; every number the report
    carried before is the same with and without them."""

    rng = np.random.default_rng(11)
    real = evaluation_frame.copy()
    # Four times as many candidate rows as real ones, so each draw uses a quarter.
    candidate = pd.concat([evaluation_frame] * 4, ignore_index=True)
    candidate["value"] = candidate["value"] + rng.normal(scale=0.5, size=len(candidate))

    single = evaluate_data(real, candidate, evaluation_schema, detection_repeats=1)
    repeated = evaluate_data(real, candidate, evaluation_schema, detection_repeats=6)

    assert "resampled" not in single.detection
    assert "overall_quality_resampled" not in single.aggregate
    for key, value in single.aggregate.items():
        assert repeated.aggregate[key] == pytest.approx(value, abs=0)
    assert repeated.detection["roc_auc"] == single.detection["roc_auc"]

    resampled = repeated.detection["resampled"]
    assert resampled["repeats"] == 6
    assert resampled["roc_auc_min"] <= resampled["roc_auc_mean"] <= resampled["roc_auc_max"]
    assert resampled["roc_auc_min"] <= single.detection["roc_auc"] <= resampled["roc_auc_max"]
    assert resampled["roc_auc_sd"] > 0.0  # the draws differ
    assert resampled["quality_score"] == pytest.approx(
        1.0 - abs(2.0 * resampled["roc_auc_mean"] - 1.0)
    )
    terms = [repeated.aggregate[key] for key in
             ("univariate_fidelity", "association_fidelity", "constraint_validity")]
    assert repeated.aggregate["overall_quality_resampled"] == pytest.approx(
        np.mean([*terms, resampled["quality_score"]])
    )

    with pytest.raises(ValueError, match="detection_repeats"):
        evaluate_data(real, candidate, evaluation_schema, detection_repeats=0)


def test_full_test_utility_uses_only_separate_training_data(evaluation_frame, evaluation_schema):
    test = evaluation_frame.iloc[:40].copy()
    test.loc[0, "outcome"] = None
    train = evaluation_frame.iloc[40:].copy()
    candidate = train.copy()
    candidate["outcome"] = candidate.outcome.map({"yes": "no", "no": "yes"})
    report = evaluate_data(test, candidate, evaluation_schema, train=train)
    assert report.detection["resampled"]["repeats"] == 20
    assert report.utility["test_rows"] == 39
    assert report.utility["candidate_train_rows"] == report.utility["real_train_rows"] == 120
    assert report.utility["real_train_score"] > report.utility["candidate_train_score"]
    assert report.privacy["training"]["candidate_matches"] == 0
    assert report.privacy["training"]["predictors"]["candidate_rate"] == 1
    assert report.overview["real_rows"] == 40
    alone = evaluate_data(test, candidate, evaluation_schema, detection_repeats=1)
    assert alone.utility["candidate_train_score"] == report.utility["candidate_train_score"]
    assert alone.utility["real_train_score"] is alone.utility["relative_score"] is None
    assert alone.utility["test_rows"] == 39
    assert "training" not in alone.privacy


def test_regression_full_test_no_refit_and_canonical_matches():
    schema = DatasetSchema("toy", (
        FeatureSpec("group", FeatureKind.CATEGORICAL, nullable=True),
        FeatureSpec("x", FeatureKind.COUNT),
        FeatureSpec("y", FeatureKind.CONTINUOUS, role=FeatureRole.TARGET),
    ))
    train = pd.DataFrame({"group": [1, 2] * 10, "x": range(20), "y": range(20)})
    candidate = train.astype(float)
    test = candidate.iloc[:10].copy()
    test["y"] += 100
    result = evaluate_data(test, candidate, schema, train=train, detection_repeats=1)
    assert result.utility["test_rows"] == 10
    assert result.utility["real_train_score"] > 99
    assert result.utility["relative_score"] == pytest.approx(1)
    assert result.privacy["training"]["candidate_unique_rate"] == 1
    assert result.privacy["training"]["reference_matches"] == 0
    assert result.privacy["training"]["predictors"]["reference_rate"] == 1
    assert result.associations["structured"]["pairs"] > 0
    assert result.associations["bias_corrected"]["retention"] is not None


def test_imputation_cannot_train_on_its_own_test_rows(evaluation_frame, evaluation_schema):
    result = evaluate_data(evaluation_frame, evaluation_frame, evaluation_schema,
                           incomplete=evaluation_frame, detection_repeats=1)
    assert result.utility["status"] == "skipped"


def test_year_limits_are_checked_only_when_observed(tmp_path):
    from tabjepa.constraints import ConstraintEngine
    from tabjepa.data.metadata import load_metadata

    path = tmp_path / "studies.yaml"
    path.write_text(
        """
metadata_version: 1
dataset: {name: studies}
columns:
  - {name: graduation, type: date, nullable: true}
  - {name: enrolled, type: count, nullable: true}
  - {name: years, type: count, nullable: true}
constraints:
  - name: start
    type: year_sum_limit
    enforcement: validate
    columns: [enrolled]
    date: graduation
  - name: duration
    type: year_sum_limit
    enforcement: validate
    columns: [enrolled, years]
    date: graduation
"""
    )
    frame = pd.DataFrame({
        "graduation": ["2024-06-01"] * 4 + [None],
        "enrolled": [2025, 2020, 2020, None, 2025],
        "years": [None, 5, 4, 3, 2],
    })
    masks = ConstraintEngine(load_metadata(path).schema).violation_masks(frame)
    assert masks["start"].tolist() == [True, False, False, False, False]
    assert masks["duration"].tolist() == [False, True, False, False, False]


def test_boolean_labels_retain_their_declared_support():
    schema = DatasetSchema("flags", (
        FeatureSpec("flag", FeatureKind.BOOLEAN, categories=("False", "True")),
        FeatureSpec("number", FeatureKind.COUNT),
    ))
    frame = pd.DataFrame({"flag": [False, True] * 8, "number": range(16)})
    report = evaluate_data(frame, frame.astype({"flag": str}), schema, detection_repeats=1)
    assert report.aggregate["constraint_validity"] == 1
    assert report.columns[0]["unknown_category_rate"] == 0
    assert report.privacy["exact_match_rate"] == 1
