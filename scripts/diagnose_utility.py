"""Compare archived evaluations and isolate the final matching step on binary tasks.

Run with python -m scripts.diagnose_utility from the checkout. No new samples are saved.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline

from baselines.common.datasets import load_dataset, verify_against_holdout
from tabjepa.association import correlation_ratio
from tabjepa.checkpoint import load_matcher
from tabjepa.evaluate import read_modeled_csv
from tabjepa.evaluation import (
    _evaluate_utility,
    _feature_transformer,
    _normalize_frame,
    target_associations,
    zero_rate_mae,
)
from tabjepa.matching import _pair


def reports(directory, baselines):
    paths = {"TabJEPA": directory / "synthetic.eval.json"}
    for method in ("ctgan", "tabularargn", "tabsyn"):
        paths[method] = baselines / method / f"{directory.name}.eval.json"
    return paths


def diagnostics(paths):
    reference = json.loads(paths["TabJEPA"].read_text())
    target = reference["overview"]["target"]
    for method, path in paths.items():
        data = json.loads(path.read_text())
        associations = data["associations"]
        for key in ("dataset", "target", "train_rows", "real_rows", "candidate_rows", "seed"):
            if data["overview"][key] != reference["overview"][key]:
                raise ValueError(f"Inconsistent {key} in {path}")
        for key in ("column_order", "real_matrix"):
            if associations[key] != reference["associations"][key]:
                raise ValueError(f"Inconsistent {key} in {path}")
        utility = data["utility"] or {}
        if utility.get("status") != "ok":
            raise ValueError(f"Missing utility in {path}. Use complete benchmark runs.")
        yield {
            "dataset": data["overview"]["dataset"],
            "method": method,
            "boosted_auc_distance": abs(data["detection"]["roc_auc_boosted"] - 0.5),
            "corrected_retention": associations["bias_corrected"]["retention"],
            "zero_rate_mae": zero_rate_mae(data["columns"]),
            "target_assoc_mae": target_associations(associations, target)["mean_absolute_error"],
            "macro_f1": utility.get("candidate_train_macro_f1"),
            "r2": utility.get("candidate_train_r2"),
        }


def compare_predictors(paths, dataset, train, test, target, feature):
    schema = dataset.schema
    reduced = replace(
        schema, features=tuple(f for f in schema.features if f.name != feature), constraints=()
    )
    for method, path in {"real": None, **paths}.items():
        data = train
        if path:
            csv = path.with_suffix("").with_suffix(".csv")
            data = _normalize_frame(read_modeled_csv(csv, dataset.metadata), schema, method)
        if data[target].isna().any() or set(data[target]) != set(test[target]):
            raise ValueError(f"Expected complete, matching target classes for {method}")
        full = _evaluate_utility(test, data, schema, target, 17)["candidate_train_score"]
        if path and not np.isclose(
            full, json.loads(path.read_text())["utility"]["candidate_train_score"]
        ):
            raise ValueError(f"Cannot reproduce archived balanced accuracy for {path}")
        reduced_score = _evaluate_utility(test, data, reduced, target, 17)["candidate_train_score"]
        pipeline = make_pipeline(
            _feature_transformer(schema, {target}).set_params(sparse_threshold=0.0),
            HistGradientBoostingClassifier(
                max_iter=200, class_weight="balanced", early_stopping=False, random_state=17
            ),
        )
        pipeline.fit(data.drop(columns=target), data[target])
        boosted = balanced_accuracy_score(test[target], pipeline.predict(test.drop(columns=target)))
        yield {
            "method": method,
            "full": full,
            "omitted": reduced_score,
            "boosted": boosted,
            "association": correlation_ratio(data[target], data[feature]),
        }


def replay(matcher, train, validation, target, feature):
    """Transfer only labels between disjoint training subsets. Score on validation."""
    index = matcher.train.columns.index(target)
    if matcher.blocks[-1] != [index] or train[target].nunique() != 2:
        raise ValueError("Replay requires a binary target in a standalone final block")
    visible = [j for j in range(len(matcher.train.columns)) if j != index]
    keys = matcher._keys(visible, index)
    minimum = matcher.plan["minimum_group_size"]
    n = len(train) // 3
    for seed in range(17, 22):
        query, pool, fit = np.split(np.random.default_rng(seed).permutation(len(train)), [n, 2 * n])
        if any(train[target].iloc[part].nunique() < 2 for part in (query, pool, fit)):
            raise ValueError(f"Insufficient class support for replay at seed {seed}")
        # The auxiliary classifier sees neither query nor donor labels during fitting.
        probe = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        probe.fit(keys[fit], train[target].iloc[fit])
        scores = probe.decision_function(keys)[:, None]
        for mode, vectors, size in (
            ("original labels", None, None),
            ("vector", keys, minimum),
            ("vector (minimum 2)", keys, 2),
            ("logistic score", scores, minimum),
        ):
            rows = train.iloc[query].reset_index(drop=True)
            if vectors is not None:
                assignment = _pair(vectors[query], vectors[pool], size, np.random.default_rng(seed))
                rows[target] = train[target].to_numpy()[pool[assignment]]
            utility = _evaluate_utility(validation, rows, matcher.schema, target, 17)
            yield {
                "mode": mode,
                "association": correlation_ratio(rows[target], rows[feature]),
                "balanced_accuracy": utility["candidate_train_score"],
            }


def probe_dataset(directory, baselines, feature):
    os.environ["TABJEPA_RUN"] = str(directory.parent.resolve())
    dataset = load_dataset(directory.name)
    print(verify_against_holdout(dataset))
    paths = reports(directory, baselines)
    target = json.loads(paths["TabJEPA"].read_text())["overview"]["target"]
    schema = dataset.schema
    if (
        feature == target
        or not schema.feature(feature).is_numeric
        or schema.feature(target).is_numeric
        or any(f.is_date for f in schema.features)
    ):
        raise ValueError("Choose a numeric predictor and discrete target in a table without dates")
    train, validation, test = [
        _normalize_frame(frame, schema, "reference") for frame in dataset.splits()
    ]
    print(
        pd.DataFrame(compare_predictors(paths, dataset, train, test, target, feature)).to_string()
    )
    matcher = load_matcher(directory / "checkpoint.pt", device="cpu")
    scores = pd.DataFrame(replay(matcher, train, validation, target, feature))
    print(scores.groupby("mode", sort=False).agg(["mean", "std"]).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch", nargs=2, type=Path, metavar=("RUN", "BASELINES"), action="append", required=True
    )
    parser.add_argument(
        "--probe",
        nargs=2,
        metavar=("DATASET", "FEATURE"),
        action="append",
        default=[],
        help="Also replay a complete-label binary classification task",
    )
    args = parser.parse_args()
    datasets = {}
    rows = []
    for run, baselines in args.batch:
        for path in sorted(run.glob("*/synthetic.eval.json")):
            directory = path.parent
            if directory.name in datasets:
                parser.error(f"Duplicate dataset {directory.name}")
            datasets[directory.name] = directory, baselines
            rows.extend(diagnostics(reports(directory, baselines)))
    if not rows:
        parser.error("No archived evaluations found")
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    print(frame.groupby("method", sort=False).mean(numeric_only=True).to_string())
    for name, feature in args.probe:
        if name not in datasets:
            parser.error(f"Dataset {name!r} missing from supplied batches")
        probe_dataset(*datasets[name], feature)


if __name__ == "__main__":
    main()
