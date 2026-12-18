"""Schema-aware quality evaluation for synthetic and imputed tabular data.

The metrics deliberately use the project's core dependencies only.  No single
score can establish that synthetic data is useful or private, so the report keeps
fidelity, dependence, detection, utility, constraints, and privacy diagnostics
separate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tabjepa.association import (
    STRUCTURE_THRESHOLD,
    association_matrix,
    mean_absolute_error,
    retention,
    structured_pairs,
)
from tabjepa.canonical import canonical_key
from tabjepa.constraints import ConstraintEngine
from tabjepa.data.dates import date_strings, numeric_values
from tabjepa.schema import DatasetSchema, FeatureRole, FeatureSpec


@dataclass(frozen=True)
class EvaluationReport:
    """Structured output from :func:`evaluate_data`."""

    overview: dict[str, Any]
    aggregate: dict[str, float | int | None]
    columns: list[dict[str, Any]]
    associations: dict[str, Any]
    detection: dict[str, Any]
    utility: dict[str, Any] | None
    constraints: dict[str, Any]
    privacy: dict[str, Any]
    imputation: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the report."""

        return _json_safe(asdict(self))


def evaluate_data(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    *,
    target: str | None = None,
    incomplete: pd.DataFrame | None = None,
    seed: int = 17,
    max_detection_rows: int = 20_000,
    detection_repeats: int = 20,
    train: pd.DataFrame | None = None,
    association_threshold: float = STRUCTURE_THRESHOLD,
) -> EvaluationReport:
    """Compare generated or imputed data with real reference data.

    ``real`` is the full test set. Supply separate real training rows in ``train``
    for a utility baseline and training overlap screens. Never fit on test rows.
    ``incomplete`` is optional.  When supplied, its null cells define the cells
    that were imputed and all three frames must be row-aligned.

    ``detection_repeats`` above 1 repeats the linear detector on that many draws of
    candidate rows and reports their mean and spread under ``detection.resampled``,
    with ``aggregate.overall_quality_resampled`` built from the mean. The headline
    ``roc_auc`` and ``overall_quality`` are not changed by it.
    """

    if not schema.features:
        raise ValueError("schema must contain at least one modeled feature")
    if max_detection_rows < 4:
        raise ValueError("max_detection_rows must be at least 4")
    if detection_repeats < 1:
        raise ValueError("detection_repeats must be at least 1")
    candidate_source = candidate.copy()
    real = _normalize_frame(real, schema, "real")
    candidate = _normalize_frame(candidate, schema, "candidate")
    if real.empty or candidate.empty:
        raise ValueError("real and candidate data must each contain at least one row")

    if train is not None:
        train = _normalize_frame(train, schema, "train")
        if train.empty:
            raise ValueError("train data must contain at least one row")
    warnings: list[str] = []
    if len(real) < 100 or len(candidate) < 100:
        warnings.append(
            "Fewer than 100 rows were supplied in at least one dataset; estimates may be noisy."
        )

    selected_target = target or _default_target(schema)
    if selected_target is not None and selected_target not in schema.column_names:
        raise ValueError(f"Unknown target column: {selected_target!r}")
    associations = _evaluate_associations(
        real, candidate, schema, seed=seed, threshold=association_threshold
    )
    constraints = _evaluate_constraints(candidate, candidate_source, schema)
    privacy = _evaluate_exact_matches(real, candidate)
    if train is not None:
        privacy["training"] = _training_matches(train, real, candidate, selected_target)
        if privacy["training"]["candidate_matches"]:
            warnings.append("Some candidate rows exactly match training rows.")
        _convert_date_columns(train, schema)
    _convert_date_columns(real, schema)
    _convert_date_columns(candidate, schema)
    column_metrics = [
        _evaluate_column(real[feature.name], candidate[feature.name], feature)
        for feature in schema.features
    ]
    fidelity = float(np.mean([metric["quality_score"] for metric in column_metrics]))

    detection = _evaluate_detection(
        real,
        candidate,
        schema,
        seed=seed,
        max_rows=max_detection_rows,
        boosted=True,
    )
    if detection.get("status") != "ok":
        warnings.append(str(detection["reason"]))
    elif detection_repeats > 1:
        detection["resampled"] = _resample_detection(
            real, candidate, schema, seed=seed, max_rows=max_detection_rows,
            repeats=detection_repeats, first=float(detection["roc_auc"]),
        )

    utility = None
    if selected_target is not None:
        if incomplete is not None:
            utility = {"status": "skipped", "target": selected_target,
                       "reason": "Imputations share rows with the test set."}
        else:
            utility = _evaluate_utility(real, candidate, schema, selected_target, seed, train)
            if train is None:
                warnings.append("No real training split supplied. Utility has no real baseline.")
        if utility.get("status") != "ok":
            warnings.append(str(utility["reason"]))

    if constraints["rows_with_any_violation"]:
        warnings.append(f"{constraints['rows_with_any_violation']} candidate rows violate metadata.")
    if privacy["exact_match_rate"] > 0:
        warnings.append(
            "Some candidate rows exactly match reference rows."
        )

    imputation = None
    if incomplete is not None:
        incomplete = _normalize_frame(incomplete, schema, "incomplete")
        _convert_date_columns(incomplete, schema)
        imputation = _evaluate_imputation(real, candidate, incomplete, schema)

    valid_constraint_rate = 1.0 - float(constraints["rows_with_any_violation_rate"])
    aggregate: dict[str, float | int | None] = {
        "univariate_fidelity": fidelity,
        "association_fidelity": associations["quality_score"],
        "detection_quality": detection.get("quality_score"),
        "constraint_validity": valid_constraint_rate,
    }
    available = [
        float(value)
        for value in aggregate.values()
        if value is not None and isinstance(value, (int, float)) and np.isfinite(value)
    ]
    aggregate["overall_quality"] = float(np.mean(available)) if available else None
    resampled = detection.get("resampled")
    if isinstance(resampled, dict):
        # Same four terms, with the detection term taken from the mean of the repeated
        # draws instead of from one. Added after ``available`` was collected, so it is
        # not itself averaged into anything.
        steadier = [
            float(resampled["quality_score"]) if key == "detection_quality" else float(value)
            for key, value in aggregate.items()
            if key != "overall_quality" and value is not None
            and isinstance(value, (int, float)) and np.isfinite(value)
        ]
        aggregate["overall_quality_resampled"] = float(np.mean(steadier))

    return EvaluationReport(
        overview={
            "dataset": schema.name,
            "real_rows": len(real),
            "train_rows": len(train) if train is not None else None,
            "candidate_rows": len(candidate),
            "columns": len(schema.features),
            "target": selected_target,
            "seed": seed,
        },
        aggregate=aggregate,
        columns=column_metrics,
        associations=associations,
        detection=detection,
        utility=utility,
        constraints=constraints,
        privacy=privacy,
        imputation=imputation,
        warnings=warnings,
    )


def _normalize_frame(frame: pd.DataFrame, schema: DatasetSchema, label: str) -> pd.DataFrame:
    duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
    if duplicates:
        raise ValueError(f"{label} data contains duplicate columns: {duplicates}")
    required = set(schema.column_names)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} data is missing schema columns: {missing}")
    normalized = frame.loc[:, schema.column_names].copy().reset_index(drop=True)
    for feature in schema.features:
        if feature.is_date:
            normalized[feature.name] = date_strings(
                numeric_values(normalized[feature.name], feature), feature.date_format
            )
        elif feature.is_numeric:
            numeric = pd.to_numeric(normalized[feature.name], errors="coerce")
            normalized[feature.name] = numeric.where(np.isfinite(numeric))
        else:
            values = normalized[feature.name]
            # Preserve boolean labels and exact spellings when the vocabulary
            # distinguishes numeric-looking strings (such as "1" and "1.0").
            keys = [canonical_key(v) for v in feature.categories]
            ambiguous = {k for k, count in Counter(keys).items() if count > 1}
            lookup = {}
            for value in pd.unique(values.dropna()):
                key = canonical_key(str(value))
                lookup[value] = str(value) if key in ambiguous else key
            normalized[feature.name] = values.map(lookup).astype(object)
    return normalized


def _convert_date_columns(frame: pd.DataFrame, schema: DatasetSchema) -> None:
    for feature in schema.features:
        if feature.is_date:
            frame[feature.name] = numeric_values(frame[feature.name], feature)


def _evaluate_column(real: pd.Series, candidate: pd.Series, feature: FeatureSpec) -> dict[str, Any]:
    real_missing = float(real.isna().mean())
    candidate_missing = float(candidate.isna().mean())
    missing_similarity = 1.0 - abs(real_missing - candidate_missing)
    common: dict[str, Any] = {
        "column": feature.name,
        "kind": feature.kind.value,
        "real_missing_rate": real_missing,
        "candidate_missing_rate": candidate_missing,
        "missing_rate_difference": candidate_missing - real_missing,
        "missing_similarity": missing_similarity,
    }
    if feature.is_numeric:
        if feature.is_date:
            common["value_unit"] = "days_since_1970-01-01"
        real_values = real.dropna().to_numpy(dtype=np.float64)
        candidate_values = candidate.dropna().to_numpy(dtype=np.float64)
        ks = _ks_statistic(real_values, candidate_values)
        wasserstein = _normalized_wasserstein(real_values, candidate_values)
        distribution_quality = 1.0 - ks
        common.update(
            {
                "metric": "kolmogorov_smirnov",
                "statistic": ks,
                "normalized_wasserstein": wasserstein,
                "real_mean": _safe_mean(real_values),
                "candidate_mean": _safe_mean(candidate_values),
                "real_std": _safe_std(real_values),
                "candidate_std": _safe_std(candidate_values),
                "real_median": _safe_median(real_values),
                "candidate_median": _safe_median(candidate_values),
                # Exact zeros use ALL rows as the denominator, matching missing
                # rates. Near-zero positive values do not count as point mass.
                "real_zero_rate": float(np.count_nonzero(real_values == 0) / len(real)),
                "candidate_zero_rate": float(np.count_nonzero(candidate_values == 0) / len(candidate)),
                "real_p99": float(np.quantile(real_values, .99)) if len(real_values) else None,
                "candidate_p99": float(np.quantile(candidate_values, .99)) if len(candidate_values) else None,
                # The KS statistic is a quantile-space measure and cannot see a tail
                # that is 10x too long: on run 20260917 creditcard scored 0.964
                # univariate fidelity with a 12.8x std ratio on V28. These two read
                # the damage directly. ``outer_bin_mass_ratio`` is the share of
                # candidate values beyond the real 1/256 and 255/256 quantiles -- the
                # preprocessor's outermost quantile bins -- relative to the real share,
                # so 1.0 is faithful and 3.0 means the generator piles three times the
                # real mass onto the extremes.
                "std_ratio": _std_ratio(real_values, candidate_values),
                "outer_bin_mass_ratio": _outer_bin_mass_ratio(real_values, candidate_values),
            }
        )
    else:
        tv, js = _categorical_distances(real, candidate)
        distribution_quality = 1.0 - tv
        declared = {canonical_key(v) for v in feature.categories}
        observed = candidate.dropna().astype(str)
        declared.update(feature.categories)
        unknown_rate = (
            float((~observed.isin(declared)).mean()) if declared and len(observed) else 0.0
        )
        common.update(
            {
                "metric": "total_variation",
                "statistic": tv,
                "jensen_shannon_distance": js,
                "real_distinct": int(real.nunique(dropna=True)),
                "candidate_distinct": int(candidate.nunique(dropna=True)),
                "unknown_category_rate": unknown_rate,
            }
        )
    common["distribution_quality"] = distribution_quality
    common["quality_score"] = 0.8 * distribution_quality + 0.2 * missing_similarity
    return common


def _std_ratio(real: np.ndarray, candidate: np.ndarray) -> float | None:
    if len(real) < 2 or len(candidate) < 2:
        return None
    real_std = float(np.std(real))
    if real_std == 0.0:
        return None
    return float(np.std(candidate) / real_std)


OUTER_BIN_PROBABILITY = 1.0 / 256.0


def _outer_bin_mass_ratio(real: np.ndarray, candidate: np.ndarray) -> float | None:
    """Candidate mass beyond the real outer quantile knots, relative to the real mass."""

    if len(real) < 2 or len(candidate) == 0:
        return None
    lower, upper = np.quantile(real, [OUTER_BIN_PROBABILITY, 1.0 - OUTER_BIN_PROBABILITY])
    if lower >= upper:
        return None
    real_share = float(np.mean((real < lower) | (real > upper)))
    if real_share == 0.0:
        return None
    candidate_share = float(np.mean((candidate < lower) | (candidate > upper)))
    return candidate_share / real_share


def _ks_statistic(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0 and len(right) == 0:
        return 0.0
    if len(left) == 0 or len(right) == 0:
        return 1.0
    left = np.sort(left)
    right = np.sort(right)
    support = np.sort(np.concatenate((left, right)))
    left_cdf = np.searchsorted(left, support, side="right") / len(left)
    right_cdf = np.searchsorted(right, support, side="right") / len(right)
    return float(np.max(np.abs(left_cdf - right_cdf)))


def _normalized_wasserstein(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0 and len(right) == 0:
        return 0.0
    if len(left) == 0 or len(right) == 0:
        return 1.0
    quantiles = np.linspace(0.0, 1.0, min(1001, max(len(left), len(right))))
    distance = float(np.mean(np.abs(np.quantile(left, quantiles) - np.quantile(right, quantiles))))
    iqr = float(np.subtract(*np.percentile(left, [75, 25])))
    scale = max(iqr, float(np.std(left)), 1e-12)
    return distance / scale


def _categorical_distances(left: pd.Series, right: pd.Series) -> tuple[float, float]:
    left_values = left.dropna().astype(str)
    right_values = right.dropna().astype(str)
    categories = sorted(set(left_values) | set(right_values))
    if not categories:
        return 0.0, 0.0
    if left_values.empty or right_values.empty:
        return 1.0, 1.0
    p = left_values.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    q = right_values.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    tv = 0.5 * float(np.abs(p - q).sum())
    midpoint = 0.5 * (p + q)
    positive_p = p > 0
    positive_q = q > 0
    kl_p = np.sum(p[positive_p] * np.log2(p[positive_p] / midpoint[positive_p]))
    kl_q = np.sum(q[positive_q] * np.log2(q[positive_q] / midpoint[positive_q]))
    return tv, float(np.sqrt(0.5 * (kl_p + kl_q)))


def _evaluate_associations(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    *,
    seed: int,
    max_rows: int = 20_000,
    threshold: float = STRUCTURE_THRESHOLD,
) -> dict[str, Any]:
    if not 0 <= threshold <= 1:
        raise ValueError("association_threshold must be between zero and one")
    real_sample = real.sample(min(len(real), max_rows), random_state=seed)
    candidate_sample = candidate.sample(min(len(candidate), max_rows), random_state=seed)
    real_matrix = association_matrix(real_sample, schema)
    candidate_matrix = association_matrix(candidate_sample, schema)
    if len(schema.features) < 2:
        mean_error = 0.0
        maximum_error = 0.0
    else:
        upper = np.triu_indices(len(schema.features), k=1)
        differences = np.abs(real_matrix[upper] - candidate_matrix[upper])
        mean_error = float(np.mean(differences))
        maximum_error = float(np.max(differences))
    return {
        "metric": "mixed_type_association_difference",
        "structured": _structured_report(real_matrix, candidate_matrix, schema, threshold),
        "bias_corrected": _structured_report(
            association_matrix(real_sample, schema, bias_corrected=True),
            association_matrix(candidate_sample, schema, bias_corrected=True),
            schema, threshold,
        ),
        "quality_score": 1.0 - mean_error,
        "mean_absolute_error": mean_error,
        "maximum_absolute_error": maximum_error,
        "real_rows": len(real_sample),
        "candidate_rows": len(candidate_sample),
        "column_order": schema.column_names,
        "real_matrix": real_matrix.tolist(),
        "candidate_matrix": candidate_matrix.tolist(),
    }


def _structured_report(real, candidate, schema, threshold):
    pairs = structured_pairs(real, threshold)
    weakest = sorted(pairs, key=lambda pair: candidate[pair] / real[pair])[:8]
    return {
        "threshold": threshold,
        "pairs": len(pairs),
        "retention": retention(real, candidate, pairs) if pairs else None,
        "assoc_error": mean_absolute_error(real, candidate, pairs) if pairs else None,
        "weakest_pairs": [
            {
                "columns": [schema.column_names[i], schema.column_names[j]],
                "real": float(real[i, j]),
                "synthetic": float(candidate[i, j]),
                "kept": min(1.0, float(candidate[i, j] / real[i, j])),
            }
            for i, j in weakest
        ],
    }


def _feature_transformer(
    schema: DatasetSchema, excluded: set[str] | None = None
) -> ColumnTransformer:
    excluded = excluded or set()
    numeric = [
        feature.name
        for feature in schema.features
        if feature.is_numeric and feature.name not in excluded
    ]
    categorical = [
        feature.name
        for feature in schema.features
        if not feature.is_numeric and feature.name not in excluded
    ]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median",
                                add_indicator=True,
                                keep_empty_features=True,
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="<MISSING>",
                                keep_empty_features=True,
                            ),
                        ),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers)


def _evaluate_detection(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    *,
    seed: int,
    max_rows: int,
    boosted: bool = False,
) -> dict[str, Any]:
    """Cross-validated real-vs-synthetic classification.

    The headline ``roc_auc`` comes from logistic regression on standardized numerics
    and one-hot categoricals, and every baseline has been scored with it, so it stays
    as it is. It is, however, a *linear* detector: it cannot see a lost interaction
    between two columns, and it barely reacts to a tail that is ten times too long.
    On run 20260917 california_housing read 0.5045 while ``population`` carried a
    1.62x standard deviation and its strongest correlations retained ~40%. With
    ``boosted`` a gradient-boosted classifier is fitted on the same folds and its AUC
    is reported alongside as ``roc_auc_boosted``; it does not enter any aggregate or
    selection score, it is there to be read.
    """

    rows_per_class = min(len(real), len(candidate), max_rows // 2)
    folds = min(5, rows_per_class)
    if folds < 2:
        return {
            "status": "skipped",
            "reason": "Detection requires at least two rows from each dataset.",
        }
    real_sample = real.sample(rows_per_class, random_state=seed)
    candidate_sample = candidate.sample(rows_per_class, random_state=seed)
    features = pd.concat((real_sample, candidate_sample), ignore_index=True)
    labels = np.concatenate((np.ones(rows_per_class), np.zeros(rows_per_class)))
    pipeline = Pipeline(
        [
            ("preprocess", _feature_transformer(schema)),
            ("classifier", LogisticRegression(max_iter=1_000, random_state=seed)),
        ]
    )
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    probabilities = cross_val_predict(
        pipeline,
        features,
        labels,
        cv=splitter,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    auc = float(roc_auc_score(labels, probabilities))
    distinguishability = abs(2.0 * auc - 1.0)
    report = {
        "status": "ok",
        "model": "cross_validated_logistic_regression",
        "rows_per_class": rows_per_class,
        "folds": folds,
        "roc_auc": auc,
        "distinguishability": distinguishability,
        "quality_score": 1.0 - distinguishability,
        "interpretation": "ROC AUC near 0.5 means the datasets are difficult to distinguish.",
    }
    if boosted:
        # Histogram gradient boosting rejects sparse input; the one-hot block can make
        # the shared transformer emit a sparse matrix, so force a dense one here.
        dense_features = _feature_transformer(schema).set_params(sparse_threshold=0.0)
        boosted_pipeline = Pipeline(
            [
                ("preprocess", dense_features),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=seed
                    ),
                ),
            ]
        )
        boosted_probabilities = cross_val_predict(
            boosted_pipeline, features, labels, cv=splitter, method="predict_proba", n_jobs=1,
        )[:, 1]
        report["roc_auc_boosted"] = float(roc_auc_score(labels, boosted_probabilities))
        report["boosted_model"] = "cross_validated_hist_gradient_boosting"
    return report


def _resample_detection(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    *,
    seed: int,
    max_rows: int,
    repeats: int,
    first: float,
) -> dict[str, Any]:
    """Mean and spread of the linear detector's AUC over repeated candidate draws.

    The headline AUC is one draw: ``min(real, candidate)`` candidate rows sampled once,
    one fold assignment. With 20,000 generated rows and a 1,100-3,300 row holdout that
    uses 6-16% of the candidate, and the draw matters. Over 30 draws the AUC's standard
    deviation was 0.006-0.016 on the five benchmark datasets (runs 20260923-171525 to
    20261212-154708 and the TabSyn outputs), which is 0.006-0.016 of
    ``overall_quality`` at two standard deviations -- the size of most differences
    that table has been read for. On run 20261212-154708 the single draw read 0.4963
    where the 30-draw mean is 0.530; on 20261212-021114, same dataset, 0.5593 against
    0.544. Their ``overall_quality`` differed by 0.028 on the single draws and by 0.008
    on the means.

    ``first`` is the headline draw and counts as one of the ``repeats``; the others use
    ``seed + 1 ...``. The real rows are the same in every draw (all of them, when the
    reference is the smaller side), so a difference between two candidates scored
    against one reference is a difference between candidates. The quality score is
    taken from the mean AUC, not averaged over draws: ``1 - |2 AUC - 1|`` folds noise
    around 0.5 into a penalty, so the mean of the scores is biased low for a good
    candidate.
    """

    values = [first]
    for offset in range(1, repeats):
        report = _evaluate_detection(
            real, candidate, schema, seed=seed + offset, max_rows=max_rows, boosted=False,
        )
        values.append(float(report["roc_auc"]))
    aucs = np.asarray(values, dtype=np.float64)
    mean = float(aucs.mean())
    return {
        "repeats": int(repeats),
        "roc_auc_mean": mean,
        "roc_auc_sd": float(aucs.std(ddof=1)),
        "roc_auc_min": float(aucs.min()),
        "roc_auc_max": float(aucs.max()),
        "quality_score": 1.0 - abs(2.0 * mean - 1.0),
    }


def sample_fidelity_metrics(
    real: pd.DataFrame, candidate: pd.DataFrame, schema: DatasetSchema, *, seed: int,
) -> dict[str, float]:
    """Validation-only marginal and detection errors using the report's metrics.

    No downstream utility fit or test rows are needed for checkpoint selection.
    Association error is computed separately on the validation reference's pairs.
    """
    real = _normalize_frame(real, schema, "validation")
    candidate = _normalize_frame(candidate, schema, "sample")
    _convert_date_columns(real, schema)
    _convert_date_columns(candidate, schema)
    columns = [_evaluate_column(real[f.name], candidate[f.name], f) for f in schema.features]
    detection = _evaluate_detection(
        real, candidate, schema, seed=seed, max_rows=2 * min(len(real), len(candidate)),
    )
    if detection["status"] != "ok":
        raise ValueError("sample-quality selection requires at least two validation/sample rows")
    return {
        "sample_marginal_error": 1.0 - float(np.mean([c["quality_score"] for c in columns])),
        "sample_detection_error": float(detection["distinguishability"]),
        "sample_detection_auc": float(detection["roc_auc"]),
    }


def _discrete_keys(series: pd.Series) -> pd.Series:
    """Canonical comparison keys for discrete cells; missing reads as ``<MISSING>``."""

    lookup = {value: canonical_key(value) for value in pd.unique(series.dropna())}
    return series.map(lambda value: lookup[value] if pd.notna(value) else "<MISSING>")


def _default_target(schema: DatasetSchema) -> str | None:
    return next(
        (feature.name for feature in schema.features if feature.role is FeatureRole.TARGET),
        None,
    )


def _evaluate_utility(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    target: str,
    seed: int,
    train: pd.DataFrame | None = None,
) -> dict[str, Any]:
    feature = schema.feature(target)
    test_real = real.dropna(subset=[target])
    candidate_valid = candidate.dropna(subset=[target])
    train_real = train.dropna(subset=[target]) if train is not None else None
    info = {
        "target": target,
        "protocol": "train_vs_candidate" if train is not None else "candidate_only",
        "test_rows": len(test_real),
        "real_train_rows": len(train_real) if train_real is not None else None,
        "candidate_train_rows": len(candidate_valid),
    }
    predictors = [name for name in schema.column_names if name != target]
    if not predictors or len(test_real) < 2 or len(candidate_valid) < 2:
        return {
            **info,
            "status": "skipped",
            "reason": "Utility requires predictors and at least two labeled test and candidate rows.",
        }

    def predict(data):
        model = (
            Ridge(alpha=1.0)
            if feature.is_numeric
            else LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=seed)
        )
        pipeline = Pipeline(
            [("preprocess", _feature_transformer(schema, {target})), ("model", model)]
        )
        pipeline.fit(data[predictors], data[target].astype(float if feature.is_numeric else str))
        return pipeline.predict(test_real[predictors])

    if feature.is_numeric:
        if train_real is not None and len(train_real) < 2:
            return {**info, "status": "skipped", "reason": "Too few labeled training rows."}
        truth = test_real[target].astype(float)
        predicted = predict(candidate_valid)
        rmse = float(np.sqrt(mean_squared_error(truth, predicted)))
        baseline = predict(train_real) if train_real is not None else None
        base_rmse = (
            float(np.sqrt(mean_squared_error(truth, baseline))) if baseline is not None else None
        )
        return {
            **info,
            "status": "ok",
            "task": "regression",
            "metric": "rmse",
            "real_train_score": base_rmse,
            "candidate_train_score": rmse,
            "relative_score": base_rmse / rmse if base_rmse is not None and rmse else None,
            "real_train_r2": float(r2_score(truth, baseline)) if baseline is not None else None,
            "candidate_train_r2": float(r2_score(truth, predicted)),
        }

    target_counts = {
        "real_target_counts": {
            str(k): int(v) for k, v in test_real[target].astype(str).value_counts().items()
        },
        "candidate_target_counts": {
            str(k): int(v) for k, v in candidate_valid[target].astype(str).value_counts().items()
        },
    }
    real_classes = set(test_real[target].astype(str))
    candidate_classes = set(candidate_valid[target].astype(str))
    # Absolute marginal error can hide a missing rare class. Compare rates,
    # rather than counts, because real and synthetic table sizes often differ.
    target_counts["target_prevalence"] = {}
    for label in sorted(real_classes | candidate_classes):
        real_rate = target_counts["real_target_counts"].get(label, 0) / len(test_real)
        candidate_rate = target_counts["candidate_target_counts"].get(label, 0) / len(
            candidate_valid
        )
        target_counts["target_prevalence"][label] = {
            "real_rate": real_rate,
            "candidate_rate": candidate_rate,
            "candidate_to_real_ratio": candidate_rate / real_rate if real_rate else None,
        }
    if (
        len(real_classes) < 2
        or len(candidate_classes) < 2
        or (train_real is not None and train_real[target].nunique() < 2)
    ):
        return {
            "status": "skipped",
            **info,
            "reason": "Classification utility requires at least two target classes in each dataset.",
            **target_counts,
        }
    truth = test_real[target].astype(str)
    baseline_prediction = predict(train_real) if train_real is not None else None
    candidate_prediction = predict(candidate_valid)
    baseline_balanced = (
        float(balanced_accuracy_score(truth, baseline_prediction))
        if baseline_prediction is not None
        else None
    )
    candidate_balanced = float(balanced_accuracy_score(truth, candidate_prediction))
    labels = sorted(real_classes | candidate_classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        candidate_prediction,
        labels=labels,
        average=None,
        zero_division=0,
    )
    baseline_recall = None
    if baseline_prediction is not None:
        _, baseline_recall, _, _ = precision_recall_fscore_support(
            truth,
            baseline_prediction,
            labels=labels,
            average=None,
            zero_division=0,
        )
    per_class = {
        label: {
            "test_support": int(support[i]),
            "candidate_precision": float(precision[i]),
            "candidate_recall": float(recall[i]),
            "candidate_f1": float(f1[i]),
            "real_train_recall": float(baseline_recall[i]) if baseline_recall is not None else None,
        }
        for i, label in enumerate(labels)
    }

    return {
        "status": "ok",
        "task": "classification",
        **target_counts,
        "per_class": per_class,
        **info,
        "metric": "balanced_accuracy",
        "real_train_score": baseline_balanced,
        "candidate_train_score": candidate_balanced,
        "relative_score": candidate_balanced / baseline_balanced if baseline_balanced else None,
        "real_train_macro_f1": float(
            f1_score(truth, baseline_prediction, average="macro", zero_division=0)
        )
        if baseline_prediction is not None
        else None,
        "candidate_train_macro_f1": float(
            f1_score(truth, candidate_prediction, average="macro", zero_division=0)
        ),
    }


def _evaluate_constraints(
    candidate: pd.DataFrame,
    candidate_source: pd.DataFrame,
    schema: DatasetSchema,
) -> dict[str, Any]:
    masks = ConstraintEngine(schema).violation_masks(candidate)
    source = candidate_source.loc[:, schema.column_names].reset_index(drop=True)
    for feature in schema.features:
        if feature.is_numeric:
            parsed = numeric_values(source[feature.name], feature)
            kind = "date" if feature.is_date else "numeric"
            masks[f"{feature.name}_{kind}_parse"] = source[feature.name].notna() & (
                parsed.isna() | ~np.isfinite(parsed)
            )
    row_violation = pd.Series(False, index=candidate.index)
    counts: dict[str, int] = {}
    rates: dict[str, float] = {}
    for name, mask in masks.items():
        normalized = mask.fillna(False).astype(bool)
        counts[name] = int(normalized.sum())
        rates[name] = float(normalized.mean())
        row_violation |= normalized
    return {
        "rows_with_any_violation": int(row_violation.sum()),
        "rows_with_any_violation_rate": float(row_violation.mean()),
        "violation_counts": counts,
        "violation_rates": rates,
    }


def _match_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    # Compare values, including nulls, independent of pandas integer/float inference.
    return pd.MultiIndex.from_frame(frame)


def _training_matches(train, real, candidate, target):
    def screen(columns):
        keys = _match_keys(train[columns])
        unique = keys[~keys.duplicated(keep=False)]
        result = {}
        for name, frame in (("candidate", candidate), ("reference", real)):
            rows = _match_keys(frame[columns])
            matches = rows.isin(keys)
            result[f"{name}_matches"] = int(matches.sum())
            result[f"{name}_rate"] = float(matches.mean())
            result[f"{name}_unique_rate"] = float(rows.isin(unique).mean())
        return result

    result = screen(list(train.columns))
    if target and len(train.columns) > 1:
        result["predictors"] = screen([c for c in train.columns if c != target])
    return result


def _evaluate_exact_matches(real: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, Any]:
    matches = _match_keys(candidate).isin(_match_keys(real))
    duplicate_rate = float(candidate.duplicated(keep=False).mean())
    return {
        "exact_real_matches": int(matches.sum()),
        "exact_match_rate": float(matches.mean()),
        "candidate_duplicate_row_rate": duplicate_rate,
        "interpretation": (
            "Exact matches and duplicates are privacy screening signals only; low values do not "
            "prove privacy."
        ),
    }


def _evaluate_imputation(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    incomplete: pd.DataFrame,
    schema: DatasetSchema,
) -> dict[str, Any]:
    if len(real) != len(candidate) or len(real) != len(incomplete):
        raise ValueError(
            "Imputation evaluation requires real, candidate, and incomplete data to have "
            "the same row count and order"
        )
    requested = incomplete.isna()
    column_results: list[dict[str, Any]] = []
    numeric_scores: list[float] = []
    discrete_scores: list[float] = []
    evaluable_cells = 0
    unfilled_cells = 0
    for feature in schema.features:
        mask = requested[feature.name] & real[feature.name].notna()
        evaluable_cells += int(mask.sum())
        result: dict[str, Any] = {
            "column": feature.name,
            "kind": feature.kind.value,
            "requested_cells": int(requested[feature.name].sum()),
            "evaluable_cells": int(mask.sum()),
        }
        if mask.any() and feature.is_numeric:
            truth = real.loc[mask, feature.name].to_numpy(dtype=np.float64)
            predictions = candidate.loc[mask, feature.name].to_numpy(dtype=np.float64)
            finite = np.isfinite(truth) & np.isfinite(predictions)
            result["scored_cells"] = int(finite.sum())
            result["unfilled_cells"] = int((~finite).sum())
            unfilled_cells += int((~finite).sum())
            if finite.any():
                error = predictions[finite] - truth[finite]
                rmse = float(np.sqrt(np.mean(error**2)))
                real_values = real[feature.name].dropna().to_numpy(dtype=np.float64)
                iqr = float(np.subtract(*np.percentile(real_values, [75, 25])))
                scale = max(iqr, float(np.std(real_values)), 1e-12)
                normalized_rmse = rmse / scale
                result.update(
                    {
                        "metric": "normalized_rmse",
                        "score": normalized_rmse,
                        "rmse": rmse,
                        "mae": float(np.mean(np.abs(error))),
                    }
                )
                numeric_scores.append(normalized_rmse)
        elif mask.any():
            truth = _discrete_keys(real.loc[mask, feature.name])
            candidate_values = candidate.loc[mask, feature.name]
            missing_predictions = int(candidate_values.isna().sum())
            predictions = _discrete_keys(candidate_values)
            accuracy = float((truth.to_numpy() == predictions.to_numpy()).mean())
            result.update(
                {
                    "metric": "accuracy",
                    "score": accuracy,
                    "scored_cells": int(mask.sum()),
                    "unfilled_cells": missing_predictions,
                }
            )
            unfilled_cells += missing_predictions
            discrete_scores.append(accuracy)
        column_results.append(result)

    observed = ~requested
    altered = 0
    observed_count = 0
    for feature in schema.features:
        mask = observed[feature.name]
        observed_count += int(mask.sum())
        if feature.is_numeric:
            left = incomplete.loc[mask, feature.name].to_numpy(dtype=np.float64)
            right = candidate.loc[mask, feature.name].to_numpy(dtype=np.float64)
            rtol = 0.0 if feature.is_date else 1e-5
            altered += int((~np.isclose(left, right, rtol=rtol, equal_nan=True)).sum())
        else:
            left = _discrete_keys(incomplete.loc[mask, feature.name])
            right = _discrete_keys(candidate.loc[mask, feature.name])
            altered += int((left.to_numpy() != right.to_numpy()).sum())
    return {
        "requested_cells": int(requested.to_numpy().sum()),
        "evaluable_cells": evaluable_cells,
        "unfilled_evaluable_cells": unfilled_cells,
        "observed_cells": observed_count,
        "altered_observed_cells": altered,
        "altered_observed_cell_rate": altered / observed_count if observed_count else 0.0,
        "mean_numeric_normalized_rmse": (
            float(np.mean(numeric_scores)) if numeric_scores else None
        ),
        "mean_categorical_accuracy": (float(np.mean(discrete_scores)) if discrete_scores else None),
        "columns": column_results,
    }


def _safe_mean(values: np.ndarray) -> float | None:
    return float(np.mean(values)) if len(values) else None


def _safe_std(values: np.ndarray) -> float | None:
    return float(np.std(values)) if len(values) else None


def _safe_median(values: np.ndarray) -> float | None:
    return float(np.median(values)) if len(values) else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
