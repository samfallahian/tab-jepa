"""Generic single-CSV loading driven entirely by dataset metadata."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tabjepa.data.metadata import DatasetMetadata, MetadataError


def load_csv_dataset(path: str | Path, metadata: DatasetMetadata) -> pd.DataFrame:
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV dataset not found: {csv_path}")
    options = metadata.csv
    names = list(metadata.input_columns) if not options.header else None
    frame = pd.read_csv(
        csv_path,
        sep=options.delimiter,
        encoding=options.encoding,
        header=0 if options.header else None,
        names=names,
        quotechar=options.quotechar,
        escapechar=options.escapechar,
        comment=options.comment,
        skiprows=options.skiprows,
        skipinitialspace=options.skipinitialspace,
        na_values=list(options.null_values),
        keep_default_na=options.keep_default_na,
        decimal=options.decimal,
        thousands=options.thousands,
        on_bad_lines="error",
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    expected = set(metadata.input_columns)
    actual = set(frame.columns)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise MetadataError(f"CSV is missing metadata columns: {missing}")
    if extra and not options.allow_extra_columns:
        raise MetadataError(
            f"CSV contains columns absent from metadata: {extra}; "
            "set csv.allow_extra_columns: true to ignore them"
        )
    if options.strip_whitespace:
        for column in frame.select_dtypes(include=["object", "string"]).columns:
            frame[column] = frame[column].astype("string").str.strip()

    for feature in metadata.schema.features:
        series = frame[feature.name]
        if feature.missing_values:
            normalized = {str(value).strip() for value in feature.missing_values}
            text = series.astype("string").str.strip()
            frame.loc[text.isin(normalized), feature.name] = pd.NA
            series = frame[feature.name]
        if feature.is_numeric:
            converted = pd.to_numeric(series, errors="coerce")
            invalid = series.notna() & converted.isna()
            if invalid.any():
                examples = series[invalid].astype(str).unique()[:5].tolist()
                raise MetadataError(
                    f"Column {feature.name!r} contains non-numeric values: {examples}"
                )
            observed = converted.dropna()
            if feature.kind.value == "count" and not (observed % 1 == 0).all():
                raise MetadataError(f"Count column {feature.name!r} contains non-integer values")
            if feature.lower is not None and (observed < feature.lower).any():
                minimum = float(observed.min())
                raise MetadataError(
                    f"Column {feature.name!r} contains value {minimum} below lower bound "
                    f"{feature.lower}"
                )
            if feature.upper is not None and (observed > feature.upper).any():
                maximum = float(observed.max())
                raise MetadataError(
                    f"Column {feature.name!r} contains value {maximum} above upper bound "
                    f"{feature.upper}"
                )
            frame[feature.name] = converted
        if not feature.nullable and frame[feature.name].isna().any():
            count = int(frame[feature.name].isna().sum())
            raise MetadataError(
                f"Non-nullable column {feature.name!r} contains {count} missing values"
            )
        if feature.categories:
            observed = set(frame[feature.name].dropna().astype(str))
            unknown = sorted(observed - set(feature.categories))
            if unknown:
                raise MetadataError(
                    f"Column {feature.name!r} contains values outside declared categories: "
                    f"{unknown[:10]}"
                )

    return frame.loc[:, metadata.schema.column_names].reset_index(drop=True)
