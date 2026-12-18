"""The reference guard in ``tabjepa-evaluate``.

Evaluating against training data is the one review finding that invalidated a whole
round of published-looking numbers while leaving no trace in the output, so the guard
that prevents a repeat is worth testing directly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from tabjepa.data.metadata import CsvOptions
from tabjepa.evaluate import _guard_reference


def _dataset(rows: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": range(rows),
            "income": ["<=50K" if index % 3 else ">50K" for index in range(rows)],
        }
    )


@pytest.fixture
def artifacts(tmp_path: Path) -> dict[str, Path]:
    frame = _dataset(100)
    source = tmp_path / "source.csv"
    frame.to_csv(source, index=False)
    holdout_path = tmp_path / "holdout.csv"
    frame.iloc[:10].to_csv(holdout_path, index=False)
    training = tmp_path / "training.csv"
    frame.iloc[20:].to_csv(training, index=False)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "format_version": 3,
            "split": {
                "seed": 17,
                "train_indices": list(range(20, 100)),
                "validation_indices": list(range(10, 20)),
                "test_indices": list(range(10)),
                "holdout_csv": str(holdout_path),
                "source_csv": str(source),
                "source_rows": 100,
            },
        },
        checkpoint,
    )
    return {
        "source": source,
        "holdout": holdout_path,
        "training": training,
        "checkpoint": checkpoint,
    }


def _guard(path: Path, artifacts: dict[str, Path], allow: bool = False) -> None:
    _guard_reference(
        pd.read_csv(path),
        path.resolve(),
        str(artifacts["checkpoint"]),
        allow_overlap=allow,
        options=CsvOptions(),
    )


def test_the_recorded_holdout_is_accepted(artifacts: dict[str, Path]) -> None:
    _guard(artifacts["holdout"], artifacts)


def test_the_full_source_csv_is_refused(artifacts: dict[str, Path]) -> None:
    with pytest.raises(SystemExit) as captured:
        _guard(artifacts["source"], artifacts)

    message = str(captured.value)
    assert "training" in message
    assert "holdout.csv" in message


def test_the_training_split_is_refused(artifacts: dict[str, Path]) -> None:
    with pytest.raises(SystemExit):
        _guard(artifacts["training"], artifacts)


def test_the_override_downgrades_the_error_to_a_warning(
    artifacts: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _guard(artifacts["source"], artifacts, allow=True)

    assert "warning" in capsys.readouterr().out


def test_an_unrelated_reference_dataset_is_not_treated_as_overlap(
    artifacts: dict[str, Path], tmp_path: Path
) -> None:
    """Rows absent from the holdout are not evidence of leakage.

    Scoring against a different real dataset is legitimate; only rows that *are*
    training rows are disqualifying.
    """

    external = tmp_path / "external.csv"
    other = _dataset(40)
    other["age"] = other["age"] + 1_000
    other.to_csv(external, index=False)

    _guard(external, artifacts)


def test_a_checkpoint_without_a_split_only_notes_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"format_version": 3}, checkpoint)
    reference = tmp_path / "reference.csv"
    _dataset(5).to_csv(reference, index=False)

    _guard_reference(
        pd.read_csv(reference),
        reference,
        str(checkpoint),
        allow_overlap=False,
        options=CsvOptions(),
    )

    assert "records no split" in capsys.readouterr().out


def test_replaced_holdout_and_validation_are_refused(artifacts):
    _dataset(100).iloc[10:20].to_csv(artifacts["holdout"], index=False)
    with pytest.raises(SystemExit, match="validation"):
        _guard(artifacts["holdout"], artifacts)
    _dataset(100).iloc[10:20].to_csv(artifacts["training"], index=False)
    with pytest.raises(SystemExit, match="validation"):
        _guard(artifacts["training"], artifacts)


def test_relocated_checkpoint_and_source_fingerprint(artifacts):
    from tabjepa.checkpoint import source_sha256

    payload = torch.load(artifacts["checkpoint"], weights_only=False)
    payload["split"]["source_csv"] = "/missing/old.csv"
    payload["split"]["source_sha256"] = source_sha256(artifacts["source"])
    torch.save(payload, artifacts["checkpoint"])
    with pytest.raises(FileNotFoundError, match="source-csv"):
        _guard(artifacts["holdout"], artifacts)

    def verify():
        return _guard_reference(
            pd.read_csv(artifacts["holdout"]), artifacts["holdout"], None, False,
            CsvOptions(), source_csv=str(artifacts["source"])
        )

    train, info = verify()
    assert info["verification"] == "sha256" and info["status"] == "checkpoint_test"
    assert train.age.tolist() == list(range(20, 100))
    artifacts["source"].write_text(artifacts["source"].read_text().replace("88,", "89,"))
    with pytest.raises(ValueError, match="fingerprint"):
        verify()


@pytest.mark.parametrize("index", [1, -1, 100, 2.5])
def test_reject_invalid_or_overlapping_indices(artifacts, index):
    payload = torch.load(artifacts["checkpoint"], weights_only=False)
    payload["split"]["train_indices"][0] = index
    torch.save(payload, artifacts["checkpoint"])
    with pytest.raises(ValueError, match="disjoint|Invalid"):
        _guard(artifacts["holdout"], artifacts)


def test_sample_and_evaluate_scores_the_written_csv(artifacts, tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from tabjepa import sample
    from tabjepa.data.metadata import load_metadata

    metadata = tmp_path / "metadata.yaml"
    metadata.write_text(
        "metadata_version: 1\ndataset: {name: test}\ncolumns:\n"
        "  - {name: age, type: count}\n"
        "  - {name: income, type: categorical, role: target}\n"
    )
    config = {
        "sampling": {"flow_steps": 2},
        "data": {"metadata_path": str(metadata), "csv_path": str(artifacts["source"])},
    }
    pre = SimpleNamespace(schema=load_metadata(metadata).schema)
    monkeypatch.setattr(sample, "load_checkpoint", lambda *args: (
        SimpleNamespace(flow=None), pre, config
    ))
    monkeypatch.setattr(sample, "synthesize", lambda *args, **kwargs: (
        _dataset(40), SimpleNamespace(repairs={}, rejection_attempts=0)
    ))
    output = tmp_path / "sample.csv"
    command = ["tabjepa-sample", "--checkpoint", str(artifacts["checkpoint"]),
               "--evaluate", "--device", "cpu", "--rows", "40", "--output", str(output),
               "--detection-repeats", "1"]
    monkeypatch.setattr(sys, "argv", command)
    sample.main()
    report = json.loads(output.with_suffix(".eval.json").read_text())
    assert report["overview"]["sampler"] == "flow"
    assert report["overview"]["reference"]["status"] == "checkpoint_test"
    assert report["utility"]["test_rows"] == 10
    assert report["utility"]["real_train_rows"] == 80
    assert report["utility"]["candidate_train_rows"] == 40
    assert "resampled" not in report["detection"]
    monkeypatch.setattr(sys, "argv", command + ["--conditions", '{"age": 1}'])
    with pytest.raises(SystemExit):
        sample.main()


def test_modeled_output_does_not_inherit_source_only_csv_settings(tmp_path):
    from tabjepa.data.metadata import load_metadata
    from tabjepa.evaluate import read_modeled_csv

    path = tmp_path / "metadata.yaml"
    path.write_text(
        "metadata_version: 1\ndataset: {name: test}\n"
        "csv: {header: false, skiprows: 1, delimiter: ';', decimal: ','}\n"
        "columns:\n  - {name: x, type: count}\n  - {name: y, type: continuous}\n"
    )
    csv = tmp_path / "holdout.csv"
    csv.write_text("x,y\n1,1.5\n2,3.5\n")
    assert read_modeled_csv(str(csv), load_metadata(path)).y.tolist() == [1.5, 3.5]
