"""Run isolation, CLI dispatch and replay with a private, temporary dataset."""

import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

from scripts import run_benchmarks as runner
from tabjepa.benchmarks import ROWS
from tabjepa.data.metadata import load_metadata


@pytest.mark.parametrize(
    "name,rows,target,missing",
    [
        ("forest_fires", 517, "area", 0),
        ("palmer_penguins", 344, "body_mass_g", 2),
        ("vega_weather", 2922, "precipitation", 0),
    ],
)
def test_public_benchmark_metadata(name, rows, target, missing):
    from tabjepa.constraints import ConstraintEngine
    from tabjepa.data.csv_loader import load_csv_dataset
    from tabjepa.schema import FeatureRole

    metadata = load_metadata(f"metadata/{name}.yaml")
    schema = metadata.schema
    assert [f.name for f in schema.features if f.role == FeatureRole.TARGET] == [target]
    assert schema.feature(target).is_numeric
    path = Path(f"data/{name}.csv")
    if not path.exists():
        pytest.skip("Run scripts/download_public_benchmarks.py to check the public source rows")
    frame = load_csv_dataset(path, metadata)
    assert len(frame) == rows
    assert frame[target].isna().sum() == missing
    masks = ConstraintEngine(schema).violation_masks(frame)
    assert not any(mask.any() for mask in masks.values())


@pytest.mark.parametrize("name", ROWS)
def test_recipes_partition_every_modeled_column(name):
    from tabjepa.schema import FeatureRole

    schema = load_metadata(f"metadata/{name}.yaml").schema
    (target,) = [f.name for f in schema.features if f.role == FeatureRole.TARGET]
    recipes = [
        yaml.safe_load(Path(f"configs/{name}{suffix}.yaml").read_text())
        for suffix in ("", "-smoke")
    ]
    assert recipes[0]["matching"] == recipes[1]["matching"]
    for config in recipes:
        blocks = config["matching"]["blocks"]
        assert blocks[-1] == [target]
        assert sorted(c for b in blocks for c in b) == sorted(schema.column_names)
        assert config["training"]["representation_epochs"] >= 1
        assert config["masking"]["prefix_probability"] > 0
        assert "sampling" not in config


@pytest.fixture
def benchmark(tmp_path, monkeypatch):
    config = yaml.safe_load(Path("configs/adult-smoke.yaml").read_text())
    config["data"].update(csv_path="data.csv", metadata_path="meta.yaml")
    config["matching"]["blocks"] = [["x"], ["y"]]
    (tmp_path / "data.csv").write_text("x,y\n" + "".join(f"{i},{i % 2}\n" for i in range(160)))
    (tmp_path / "meta.yaml").write_text(
        "metadata_version: 1\ndataset: {name: demo}\ncolumns:\n  - {name: x, type: count}\n  - {name: y, type: categorical, role: target}\n"
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/adult-smoke.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(Path("src").resolve()))

    def run(*args):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "bench",
                "--datasets",
                "adult",
                "--device",
                "cpu",
                "--detection-repeats",
                "1",
                *map(str, args),
            ],
        )
        runner.main()

    return run


def test_dry_run_and_invalid_plans_have_no_side_effects(benchmark, tmp_path, capsys):
    benchmark("--smoke", "--dry-run", "--training-seed", 51)
    calls = capsys.readouterr().out
    assert "--training-seed 51" in calls
    assert "--target-matching auto" in calls
    assert "tabjepa-sample" in calls and "tabjepa-evaluate" in calls
    for args in [
        ("--stage", "evaluate"),
        ("--stage", "train", "--target-matching", "logistic"),
        ("--datasets", "adult,adult"),
        ("--datasets", "bogus"),
        ("--rows", 0),
    ]:
        with pytest.raises(SystemExit):
            benchmark("--smoke", *args)
    assert not (tmp_path / "artifacts").exists()


def test_fresh_run_rescore_and_fingerprint_checks(benchmark, tmp_path):
    import torch

    from tabjepa import load_matcher, synthesize
    from tabjepa.checkpoint import CURRENT_FORMAT

    run = tmp_path / "new run"
    benchmark("--smoke", "--out", run, "--rows", 17, "--seed", 23)
    assert (tmp_path / "artifacts/smoke-runs/latest").resolve() == run
    original = run / "adult"
    checkpoint = original / "checkpoint.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["format_version"] == CURRENT_FORMAT
    assert all(k.startswith(("online_", "predictor.")) for k in payload["predictor_state"])
    original_report = json.loads((original / "synthetic.eval.json").read_text())
    generation = original_report["overview"]["generation"]
    assert generation["seed"] == 23 and generation["donors"] == 128
    assert original_report["overview"]["reference"]["status"] == "checkpoint_test"
    assert generation["training_matches"] == 0
    assert (run / "summary.md").exists() and (run / "summary.csv").exists()
    with (run / "summary.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert (row["target_matching"], row["generation_seed"]) == ("logistic", "23")
    assert json.loads((run / "run.json").read_text())["target_matching"] == "auto"
    target = original_report["associations"]["target"]
    assert float(row["target_assoc_mae"]) == target["mean_absolute_error"]
    assert 0 <= float(row["zero_rate_mae"]) <= 1
    with pytest.raises(SystemExit):
        benchmark("--smoke", "--out", run)
    retry = tmp_path / "retry"
    benchmark("--from-run", run, "--out", retry, "--stage", "evaluate", "--seed", 77)
    updated = json.loads((retry / "adult/synthetic.eval.json").read_text())
    assert updated["overview"]["generation"] == generation
    assert updated["overview"]["evaluation_seed"] == 77
    assert (original / "synthetic.csv").read_bytes() == (
        retry / "adult/synthetic.csv"
    ).read_bytes()
    trial = tmp_path / "vector"
    benchmark(
        "--from-run", run, "--out", trial, "--stage", "postprocess",
        "--target-matching", "vector",
    )
    with (trial / "summary.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert (row["target_matching"], row["generation_seed"]) == ("vector", "17")
    assert json.loads((trial / "run.json").read_text())["target_matching"] == "vector"
    trial_report = json.loads((trial / "adult/synthetic.eval.json").read_text())
    trial_generation = trial_report["overview"]["generation"]
    assert trial_generation["plan"]["target_matching"] == "vector"
    assert trial_generation["rows"] == 17
    assert trial_generation["provenance"] == generation["provenance"]
    assert (
        trial_report["utility"]["real_train_score"]
        == original_report["utility"]["real_train_score"]
    )
    (original / "holdout.csv").unlink()
    matcher = load_matcher(checkpoint, "cpu")
    assert len(synthesize(matcher, rows=5)[0]) == 5
    (tmp_path / "data.csv").write_text("x,y\n1,2\n")
    with pytest.raises(ValueError, match="fingerprint"):
        load_matcher(checkpoint, "cpu")


def test_baseline_column_plan_includes_date():
    from baselines.make_inputs import ctgan_config, tabsyn_info, tabularargn_config

    name = "palmer_penguins"
    ctgan = ctgan_config(name)
    assert "date_egg" in ctgan["numeric_columns"]
    assert "bill_length_mm" in ctgan["null_encoded_columns"]
    prep, info = tabsyn_info(name)
    assert prep["csv_columns"].index("date_egg") in info["num_col_idx"]
    table = tabularargn_config(name)["generator_config"]["tables"][0]
    assert len(table["columns"]) == 11


def test_baseline_postprocess_preserves_boolean_labels():
    import pandas as pd

    from baselines.common.postprocess import finalize
    from tabjepa.schema import DatasetSchema, FeatureKind, FeatureSpec

    schema = DatasetSchema("demo", (FeatureSpec("label", FeatureKind.BOOLEAN),))
    reference = pd.DataFrame({"label": [True, False]})
    generated = pd.DataFrame({"label": pd.Series(["True", "False", "_RARE_", None], dtype="string")})

    final, report = finalize(generated, schema, reference=reference)

    assert final["label"].iloc[:3].tolist() == ["True", "False", "_RARE_"]
    assert pd.isna(final["label"].iloc[3])
    assert report["missing_rate"] == {"label": 0.25}


def test_imputation_benchmark_scores_only_hidden_holdout_cells(benchmark, tmp_path, monkeypatch):
    from scripts import evaluate_imputation

    run = tmp_path / "benchmark"
    benchmark("--stage", "train", "--smoke", "--out", run)
    output = tmp_path / "masked"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "impute",
            "--run",
            str(run),
            "--out",
            str(output),
            "--max-rows",
            "3",
            "--completions",
            "4",
            "--device",
            "cpu",
        ],
    )
    evaluate_imputation.main()
    score = json.loads((output / "adult/metrics.json").read_text())
    assert score["column"] == "y" and score["scored"] == 3
    assert score["reference"]["status"] == "checkpoint_test"
    assert 0 <= score["brier"] <= 2
