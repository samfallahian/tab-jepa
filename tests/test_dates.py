from datetime import date

import numpy as np
import pandas as pd
import pytest
import torch

from tabjepa.constraints import ConstraintEngine
from tabjepa.data import TabularPreprocessor, load_csv_dataset, load_metadata
from tabjepa.data.metadata import MetadataError
from tabjepa.models.tokenizer import CalendarDateEmbedding
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureSpec, ValueState
from tabjepa.synthesis import encode_conditions, encode_imputation


def test_dates_round_trip_at_whole_day_resolution(tmp_path):
    metadata_path = tmp_path / "dates.yaml"
    metadata_path.write_text(
        """
metadata_version: 1
dataset: {name: dates}
csv: {date_format: "%d/%m/%Y"}
columns:
  - name: start
    type: date
    bounds: {lower: 1969-12-31, upper: "02/03/2024"}
  - name: middle
    type: date
    nullable: true
  - name: end
    type: date
    format: "%Y%m%d"
    nullable: true
    missing_values: [unknown]
constraints:
  - name: chronological
    type: ordering
    enforcement: validate
    columns: [start, middle, end]
"""
    )
    csv = tmp_path / "dates.csv"
    csv.write_text("start,middle,end\n31/12/1969,,19700101\n29/02/2024,,unknown\n")
    metadata = load_metadata(metadata_path)
    frame = load_csv_dataset(csv, metadata)
    pre = TabularPreprocessor(metadata.schema).fit(frame)
    pre = TabularPreprocessor.from_state_dict(pre.to_state_dict())
    encoded = pre.transform(frame)
    assert np.all(encoded.states[:, 1] == ValueState.NATURAL_MISSING)
    pd.testing.assert_frame_equal(pre.inverse_transform(encoded), frame)

    # Valid conditions can extend past the fitted quantile grid and must survive intact.
    conditions = encode_conditions(pre, {"start": date(2024, 3, 1)}, rows=1)
    assert conditions.frame.at[0, "start"] == "01/03/2024"
    observed = encode_imputation(pre, pd.DataFrame({"start": ["01/03/2024"]}, index=[7]))
    assert observed.frame.at[0, "start"] == "01/03/2024"
    invalid_order = frame.assign(end=pd.Series(["19691230", pd.NA], dtype="string"))
    assert ConstraintEngine(pre.schema).violation_masks(invalid_order)["chronological"].tolist() == [True, False]
    with pytest.raises(ValueError, match="chronological"):
        encode_conditions(pre, {"start": "29/02/2024", "end": "20240228"}, rows=1)

    csv.write_text("start,middle,end\n29/02/2023,,20230301\n")
    with pytest.raises(MetadataError, match="invalid dates"):
        load_csv_dataset(csv, metadata)
    csv.write_text("start,middle,end\n03/03/2024,,20240303\n")
    with pytest.raises(MetadataError, match="above upper bound 02/03/2024"):
        load_csv_dataset(csv, metadata)


def test_date_embedding_uses_weekday_and_leap_year_position():
    feature = FeatureSpec("day", FeatureKind.DATE)
    schema = DatasetSchema("date_embedding", (feature,))
    frame = pd.DataFrame({"day": ["2024-01-01", "2024-01-08", "2024-02-29", "2025-01-01"]})
    pre = TabularPreprocessor(schema).fit(frame)
    token = CalendarDateEmbedding(4, 8, pre, feature)
    calendar = []
    token.calendar_projection.register_forward_pre_hook(lambda _layer, args: calendar.append(args[0]))
    embedded = token(torch.from_numpy(pre.transform(frame).values[:, 0]))

    assert embedded.shape == (4, 4)
    phases = calendar[0]
    torch.testing.assert_close(phases[0, [0, 2]], phases[1, [0, 2]])
    torch.testing.assert_close(phases[[0, 3], 1], torch.zeros(2))
    torch.testing.assert_close(phases[2, 1], torch.tensor(np.sin(2 * np.pi * 59 / 366), dtype=torch.float32))
