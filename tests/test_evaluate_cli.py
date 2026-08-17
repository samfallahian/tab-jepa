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
