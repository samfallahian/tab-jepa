from __future__ import annotations

import sys

import pytest

from tabjepa import config, train


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data.csv").write_text("value\n1\n2\n3\n")
    (tmp_path / "metadata.yaml").write_text(
        "metadata_version: 1\n"
        "dataset:\n  name: Demo / dataset\n"
        "columns:\n  - name: value\n    type: count\n"
    )
    return ["--csv-path", "data.csv", "--metadata-path", "metadata.yaml"]


def test_training_without_config_uses_defaults(tmp_path, dataset, monkeypatch):
    received = []
    monkeypatch.setattr(sys, "argv", ["tabjepa-train", *dataset])
    monkeypatch.setattr(train, "run", received.append)
    train.main()

    [settings] = received
    assert settings["data"]["csv_path"] == str(tmp_path / "data.csv")
    assert settings["data"]["metadata_path"] == str(tmp_path / "metadata.yaml")
    assert settings["output"]["directory"] == str(tmp_path / "artifacts/Demo-dataset")
    assert settings["training"]["flow_selection"] == "auto"
    assert settings["training"]["learning_rate"] == 0.0003


@pytest.mark.parametrize("flags", [[], ["--csv-path", "data.csv"], ["--metadata-path", "meta.yaml"]])
def test_training_without_config_requires_both_data_paths(flags, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["tabjepa-train", *flags])
    with pytest.raises(SystemExit) as error:
        train.main()
    assert error.value.code == 2
    assert "--csv-path and --metadata-path are required without --config" in capsys.readouterr().err


def test_generated_config_runs_with_only_config_flag(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tabjepa-generate-config", *dataset])
    config.main()
    generated = tmp_path / "configs/Demo-dataset.yaml"
    text = generated.read_text()
    assert "_config_path" not in text
    with pytest.raises(SystemExit) as error:
        config.main()
    assert error.value.code == 2
    assert generated.read_text() == text

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(sys, "argv", ["tabjepa-train", "--config", str(generated)])
    received = []
    monkeypatch.setattr(train, "run", received.append)
    train.main()
    [settings] = received
    assert settings["data"]["csv_path"] == str(tmp_path / "data.csv")
    assert settings["data"]["metadata_path"] == str(tmp_path / "metadata.yaml")
    assert settings["output"]["directory"] == str(tmp_path / "artifacts/Demo-dataset")


def test_generator_accepts_config_and_artifact_destinations(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "tabjepa-generate-config", *dataset,
        "--output", "nested/configs/custom.yaml", "--output-directory", "results/demo",
    ])
    config.main()
    settings = config.load_config(tmp_path / "nested/configs/custom.yaml")
    assert settings["output"]["directory"] == str(tmp_path / "results/demo")


@pytest.mark.parametrize("rows, expected", [(45, "loss"), (100, "sample_quality")])
def test_auto_flow_selection_uses_actual_validation_size(rows, expected):
    settings = {"flow_selection": "auto", "association_rows": 2000}
    resolved = train._resolve_training_config(settings, rows)
    assert resolved["flow_selection"] == expected
    assert resolved["association_rows"] == (2000 if expected == "sample_quality" else 0)
    assert settings["flow_selection"] == "auto"
