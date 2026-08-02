from __future__ import annotations

from pathlib import Path

import pandas as pd

from tabjepa.data.adult import ADULT_COLUMNS, load_adult


def _row(income: str) -> str:
    values = [
        "39",
        "State-gov",
        "77516",
        "Bachelors",
        "13",
        "Never-married",
        "Adm-clerical",
        "Not-in-family",
        "White",
        "Male",
        "2174",
        "0",
        "40",
        "?",
        income,
    ]
    return ", ".join(values)


def test_loads_official_train_and_test_shapes(tmp_path: Path) -> None:
    (tmp_path / "adult.data").write_text(_row("<=50K") + "\n", encoding="utf-8")
    (tmp_path / "adult.test").write_text(
        "|1x3 Cross validator\n" + _row(">50K.") + "\n", encoding="utf-8"
    )
    train = load_adult(tmp_path, split="train", download=False)
    test = load_adult(tmp_path, split="test", download=False)
    assert list(train.columns) == ADULT_COLUMNS
    assert train.loc[0, "income"] == "<=50K"
    assert test.loc[0, "income"] == ">50K"
    assert pd.isna(train.loc[0, "native-country"])
