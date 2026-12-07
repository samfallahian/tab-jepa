#!/usr/bin/env python3
"""Generate partially observed ("fraction") datasets for imputation testing.

For every dataset declared in ``configs/*.yaml`` this writes, per missing rate:

    <out>/<name>/<name>_complete.csv        canonical complete frame (ground truth)
    <out>/<name>/<name>_mcar<rate>_masked.csv   input for ``tabjepa-impute --input``
    <out>/<name>/<name>_mcar<rate>_mask.csv     1 where a cell was artificially removed

and prints the exact ``tabjepa-impute`` invocation for each dataset, including the
``--na-value`` token and the ``--observed-null-columns`` list.


Why the canonical frame is produced by the repo's own loader
-----------------------------------------------------------
The masked CSV must contain values spelled *exactly* the way the fitted
preprocessor spells them, because ``synthesis.encode_imputation`` hard-fails on any
observed cell whose value falls outside the fitted vocabulary::

    raise ValueError(f"Unknown values for observed column {name!r}: {bad_values}")
                                                    -- src/tabjepa/synthesis.py:236

The decisive reason is that metadata-declared nulls are *not* applied by
``tabjepa-impute``, which reads its input with a plain
``pd.read_csv(input_path, na_values=args.na_value)`` (``src/tabjepa/impute.py:64``)
rather than through ``load_csv_dataset``. Sentinels such as bank's ``unknown`` or
``pdays: -1`` would otherwise arrive at the model as literal observed values outside
the vocabulary. Emitting the loader's output means those cells are already blank in
the file.

Integer/float respelling used to be a second reason: ``csv_loader.py:57`` assigns
``pd.NA`` into an already-parsed column and upcasts int64 to float64, so the fitted
vocabulary for a nullable integer-coded categorical reads ``["1.0", "2.0", "3.0"]``
rather than ``["1", "2", "3"]`` (live in ``metadata/heart_disease.yaml`` for
``thal``). That no longer decides anything: the preprocessor's vocabulary lookup now
falls back to ``canonical.canonical_key``, so both spellings resolve. Going through
the loader is still the right default -- it is the only way to be sure the file
matches what the model was fitted on -- but it is no longer load-bearing for this.

Column selection is free: ``load_csv_dataset`` returns
``frame.loc[:, metadata.schema.column_names]``, and ``role: ignore`` columns are
never modeled (``data/metadata.py:97``), so creditcard's ``Time`` is dropped
automatically. That matters because ``encode_imputation`` also rejects any column
it does not model (``synthesis.py:204-206``).


Masking policy
--------------
MCAR: a fixed number of cells, drawn uniformly without replacement from the pool of
eligible cells, is blanked. Eligible = every cell of a column that is neither
declared ``nullable`` nor observed to contain a null in the source.

Holding artificial masks out of nullable columns keeps two things separable that
are otherwise conflated. A null in a nullable column is a real statement about the
world ("not collected", "not applicable") and should be fed to the model as
*context* via ``--observed-null-columns``; a null produced here is a request to
fill a cell whose true value we know and want to score against. If both lived in
one column, ``--observed-null-columns`` would silence the artificial targets too.
It also guarantees every masked cell has a ground truth to score against.

Rows are guaranteed to retain at least ``--min-observed`` real values, so no row
degenerates into unconditional generation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SENTINEL_DEFAULT = "__NA__"
DEFAULT_RATES = (0.1, 0.2, 0.3, 0.5)
RATE_PRECISION = 10_000  # rates are distinguished to 0.01 percentage points


def _rate_key(rate: float) -> int:
    """Canonical integer identity of a rate, used for BOTH the seed and the tag."""

    return round(rate * RATE_PRECISION)


def _rate_tag(rate: float) -> str:
    key = _rate_key(rate)
    whole, fraction = divmod(key, 100)
    return f"mcar{whole:02d}" if fraction == 0 else f"mcar{whole:02d}p{fraction:02d}"


def _relative(path: Path, root: Path) -> str:
    """Repo-relative when possible, absolute otherwise.

    ``--output-dir`` explicitly accepts absolute paths, and ``Path.relative_to``
    raises for anything outside the repo -- which used to kill the run after every
    CSV had already been written but before the manifest was saved.
    """

    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


# --------------------------------------------------------------------------- #
# Importing the repo's loader
# --------------------------------------------------------------------------- #
def _import_loader(repo_root: Path):
    """Return ``(load_metadata, load_csv_dataset)`` from the installed package.

    Falls back to loading the two modules directly from ``src/`` behind stub
    package objects. ``tabjepa/__init__.py`` and ``tabjepa/data/__init__.py``
    import torch; the metadata and CSV code paths themselves need only pandas, so
    the stubs make this script runnable in environments without a working torch
    build (the repo's ``.venv`` holds macOS binaries and is not importable from a
    Linux sandbox).
    """

    try:
        from tabjepa.data.csv_loader import load_csv_dataset
        from tabjepa.data.metadata import load_metadata

        return load_metadata, load_csv_dataset
    except ImportError:  # pragma: no cover - only without an importable torch
        # Expected when the package __init__ chain cannot import torch; the
        # direct-from-source fallback below covers exactly that case.
        pass

    src = repo_root / "src" / "tabjepa"
    if not (src / "data" / "csv_loader.py").is_file():
        raise SystemExit(f"Cannot locate tabjepa sources under {src}")
    for name, path in (("tabjepa", src), ("tabjepa.data", src / "data")):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.__path__ = [str(path)]
            sys.modules[name] = stub
    for dotted in ("tabjepa.schema", "tabjepa.data.metadata", "tabjepa.data.csv_loader"):
        if dotted in sys.modules and hasattr(sys.modules[dotted], "__file__"):
            continue
        path = src.joinpath(*dotted.split(".")[1:]).with_suffix(".py")
        spec = importlib.util.spec_from_file_location(dotted, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[dotted] = module
        spec.loader.exec_module(module)
    return (
        sys.modules["tabjepa.data.metadata"].load_metadata,
        sys.modules["tabjepa.data.csv_loader"].load_csv_dataset,
    )


# --------------------------------------------------------------------------- #
# Dataset discovery
# --------------------------------------------------------------------------- #
def discover_datasets(repo_root: Path, only: list[str] | None) -> list[dict]:
    """Pair each non-smoke config with its CSV and metadata.

    Discovery is config-driven rather than a hardcoded table so the script keeps
    working as datasets are added, and so it picks up the deliberate indirections
    already encoded there -- notably ``configs/heart_disease.yaml``, which points
    at the *deduplicated* ``data/heart_disease_cleveland.csv`` rather than the
    1,025-row Kaggle redistribution that contains only 302 unique rows.
    """

    found = []
    for config_path in sorted((repo_root / "configs").glob("*.yaml")):
        if config_path.name == "default.yaml" or config_path.name.endswith("-smoke.yaml"):
            continue
        payload = yaml.safe_load(config_path.read_text()) or {}
        data = payload.get("data") or {}
        csv_path, metadata_path = data.get("csv_path"), data.get("metadata_path")
        if not csv_path or not metadata_path:
            print(f"  skip {config_path.name}: no data.csv_path/metadata_path", file=sys.stderr)
            continue
        name = config_path.stem
        if only and name not in only:
            continue
        found.append(
            {
                "name": name,
                "config": config_path,
                "csv": repo_root / csv_path,
                "metadata": repo_root / metadata_path,
                "holdout": repo_root / "artifacts" / name / "holdout.csv",
            }
        )
    return found


# --------------------------------------------------------------------------- #
# Masking
# --------------------------------------------------------------------------- #
def eligible_columns(frame: pd.DataFrame, schema) -> tuple[list[str], dict[str, str]]:
    """Split columns into maskable and protected (mapping name -> reason).

    Protected = declared ``nullable`` (reason ``nullable``) or carrying a null in
    the source (reason ``natural-null``). Both tests are applied because they can
    disagree: a column may be declared nullable yet happen to contain no nulls, and
    masking it would still muddy the meaning of ``--observed-null-columns``.

    Note for anyone reading this against an older checkout: int-coded *categorical*
    columns used to be protected here as well. Blanking one cell of an int64 column
    upcasts it to float64, so every surviving ``0`` reached the model spelled
    ``"0.0"`` and was rejected at ``synthesis.py:236`` -- which cost heart_disease 7
    of its 12 maskable columns. That was a defect in the vocabulary lookup, not a
    property of the data, and it is fixed: ``_DiscreteState`` now carries a
    ``canonical_key`` index and ``preprocessing._transform_discrete`` falls back to
    it, so ``"0"`` and ``"0.0"`` resolve to the same category. Those columns are
    maskable again.
    """

    protected: dict[str, str] = {}
    maskable: list[str] = []
    for name in frame.columns:
        if schema.feature(name).nullable:
            protected[name] = "nullable"
        elif frame[name].isna().any():
            protected[name] = "natural-null"
        else:
            maskable.append(name)
    return maskable, protected


def mcar_mask(
    frame: pd.DataFrame,
    maskable: list[str],
    rate: float,
    rng: np.random.Generator,
    min_observed: int,
) -> pd.DataFrame:
    """Boolean frame, True where a cell should be artificially removed."""

    mask = pd.DataFrame(False, index=frame.index, columns=frame.columns)
    if not maskable or rate <= 0:
        return mask

    n_rows, n_cols = len(frame), len(maskable)
    pool = n_rows * n_cols
    n_draw = round(rate * pool)
    if n_draw <= 0:
        return mask
    # Exact count rather than per-cell Bernoulli: the realised rate is then the
    # requested rate, which is what a sweep across rates needs in order for the
    # x-axis to mean anything.
    flat = rng.choice(pool, size=min(n_draw, pool), replace=False)
    block = np.zeros(pool, dtype=bool)
    block[flat] = True
    block = block.reshape(n_rows, n_cols)
    for offset, name in enumerate(maskable):
        mask[name] = block[:, offset]

    # Guarantee a conditioning context. "Observed" counts only real values: a
    # natural null is absence, not a value, so a row left with nothing but natural
    # nulls would be unconditional generation rather than imputation.
    real = frame.notna().to_numpy() & ~mask.to_numpy()
    deficit = np.flatnonzero(real.sum(axis=1) < min_observed)
    if deficit.size:
        col_index = {name: i for i, name in enumerate(frame.columns)}
        maskable_idx = np.array([col_index[name] for name in maskable])
        mask_values = mask.to_numpy()
        present = frame.notna().to_numpy()
        for row in deficit:
            # Only cells we masked ourselves, and only where a true value exists,
            # can be given back.
            candidates = maskable_idx[
                mask_values[row, maskable_idx] & present[row, maskable_idx]
            ]
            if candidates.size == 0:
                continue
            need = min_observed - int(real[row].sum())
            give_back = rng.choice(candidates, size=min(need, candidates.size), replace=False)
            mask_values[row, give_back] = False
        mask = pd.DataFrame(mask_values, index=frame.index, columns=frame.columns)
    return mask


def apply_mask(frame: pd.DataFrame, mask: pd.DataFrame, sentinel: str) -> pd.DataFrame:
    """Blank the masked cells, writing ``sentinel`` (or leaving them empty).

    Every column that loses a cell is cast to ``object`` first. Assigning a string
    sentinel into a float column would otherwise either raise or silently coerce,
    and for an empty sentinel the cast keeps ``to_csv`` from re-formatting the
    surviving numbers.
    """

    out = frame.copy()
    for name in frame.columns:
        column_mask = mask[name].to_numpy()
        if not column_mask.any():
            continue
        # The cast is applied in BOTH branches. With an empty sentinel, assigning
        # pd.NA into an int64 column would upcast it to float64 and the file would
        # then spell 46 as "46.0" -- corrupting the value the vocabulary expects.
        out[name] = out[name].astype(object)
        out.loc[column_mask, name] = sentinel if sentinel else pd.NA
    return out


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def build(args) -> int:
    repo_root = Path(args.repo_root).expanduser().resolve()
    load_metadata, load_csv_dataset = _import_loader(repo_root)
    datasets = discover_datasets(repo_root, args.datasets)
    if not datasets:
        raise SystemExit("No datasets discovered. Check --repo-root / --datasets.")

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = repo_root / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    manifest, commands, total_bytes = [], [], 0

    for spec in datasets:
        name = spec["name"]
        metadata = load_metadata(spec["metadata"])
        schema = metadata.schema
        canonical = load_csv_dataset(spec["csv"], metadata)

        source = "full"
        if args.source in ("auto", "holdout") and spec["holdout"].is_file():
            # Prefer the persisted test split: imputing rows the model trained on
            # measures memorisation, not imputation.
            holdout = pd.read_csv(spec["holdout"])
            missing_cols = set(schema.column_names) - set(holdout.columns)
            if missing_cols:
                print(f"  {name}: holdout missing {sorted(missing_cols)}; using full CSV")
            else:
                # Match the loader's dtypes so serialization is byte-identical --
                # this is what keeps heart's `thal` spelled "3.0" and not "3".
                holdout = holdout.loc[:, schema.column_names]
                for column in holdout.columns:
                    want = canonical[column].dtype
                    try:
                        holdout[column] = holdout[column].astype(want)
                    except (TypeError, ValueError) as error:
                        # Do not swallow this. pandas raises IntCastingNaNError (a
                        # ValueError) when the holdout slice carries a blank in a
                        # column the loader typed as int -- leaving it float64 would
                        # spell 5 as "5.0" and be rejected as out-of-vocabulary.
                        raise SystemExit(
                            f"{name}: cannot harmonise holdout column {column!r} to "
                            f"{want} ({error}); re-run with --source full"
                        ) from error
                canonical = holdout.reset_index(drop=True)
                source = "holdout"
        elif args.source == "holdout":
            print(f"  {name}: no holdout at {spec['holdout']}; using full CSV")

        rng = np.random.default_rng(args.seed)
        if args.max_rows and len(canonical) > args.max_rows:
            keep = rng.choice(len(canonical), size=args.max_rows, replace=False)
            canonical = canonical.iloc[np.sort(keep)].reset_index(drop=True)
            source += f"+subsample{args.max_rows}"

        maskable, protected = eligible_columns(canonical, schema)
        if not maskable:
            print(f"  {name}: no maskable columns; skipped")
            continue
        if args.min_observed > len(maskable):
            # Otherwise the give-back loop silently under-delivers: it can only
            # return cells it masked, so the guarantee would not hold.
            raise SystemExit(
                f"{name}: --min-observed {args.min_observed} exceeds the {len(maskable)} "
                "maskable columns; the row guarantee cannot be met"
            )

        dataset_dir = out_root / name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        truth_path = dataset_dir / f"{name}_complete.csv"
        canonical.to_csv(truth_path, index=False)
        total_bytes += truth_path.stat().st_size

        nullable = [n for n in schema.column_names if schema.feature(n).nullable]
        natural_nulls = int(canonical.isna().to_numpy().sum())

        print(
            f"\n{name}: {len(canonical):,} rows x {len(canonical.columns)} cols "
            f"(source={source})"
        )
        print(f"  maskable  ({len(maskable):2d}): {', '.join(maskable)}")
        by_reason: dict[str, list[str]] = {}
        for column, reason in protected.items():
            by_reason.setdefault(reason, []).append(column)
        print(f"  protected ({len(protected):2d}): natural nulls {natural_nulls:,}")
        for reason, columns in sorted(by_reason.items()):
            print(f"      {reason:22s} {', '.join(columns)}")

        for rate in args.rates:
            # One canonical integer key for BOTH the seed and the filename tag.
            # Deriving them at different precisions (1000 vs 100) meant
            # --rates 0.1 0.104 produced two different masks that overwrote each
            # other at the same path.
            key = _rate_key(rate)
            # Independent stream per rate, derived from the base seed, so adding a
            # rate to the sweep does not perturb the others.
            rate_rng = np.random.default_rng([args.seed, key])
            mask = mcar_mask(canonical, maskable, rate, rate_rng, args.min_observed)
            masked = apply_mask(canonical, mask, args.na_token)

            tag = _rate_tag(rate)
            masked_path = dataset_dir / f"{name}_{tag}_masked.csv"
            mask_path = dataset_dir / f"{name}_{tag}_mask.csv"
            masked.to_csv(masked_path, index=False, na_rep="")
            mask.astype(np.int8).to_csv(mask_path, index=False)
            total_bytes += masked_path.stat().st_size + mask_path.stat().st_size

            n_masked = int(mask.to_numpy().sum())
            pool = len(canonical) * len(maskable)
            rows_touched = int(mask.any(axis=1).sum())
            realised = n_masked / pool if pool else 0.0
            print(
                f"    {tag}: masked {n_masked:,}/{pool:,} eligible cells "
                f"({realised:.2%}) across {rows_touched:,} rows -> {masked_path.name}"
            )
            # The min-observed give-back can claw back a large share of the draw on
            # narrow frames -- in the limit (one maskable column) it returns every
            # cell and writes a file identical to the complete one. Say so rather
            # than recording a rate the file does not have.
            if rate > 0 and abs(realised - rate) > 0.01 * rate:
                print(
                    f"      WARNING: realised {realised:.2%} != requested {rate:.2%}; "
                    f"the --min-observed {args.min_observed} guarantee returned "
                    f"{round(rate * pool) - n_masked:,} cells"
                )
            manifest.append(
                {
                    "dataset": name,
                    "rate": rate,
                    "realised_rate": realised,
                    "source": source,
                    "rows": len(canonical),
                    "masked_cells": n_masked,
                    "eligible_cells": pool,
                    "rows_touched": rows_touched,
                    "maskable_columns": maskable,
                    "protected_columns": protected,
                    "masked_csv": _relative(masked_path, repo_root),
                    "mask_csv": _relative(mask_path, repo_root),
                    "truth_csv": _relative(truth_path, repo_root),
                }
            )

        observed_null = ",".join(nullable)
        example_rate = args.rates[min(1, len(args.rates) - 1)]
        example_input = dataset_dir / f"{name}_{_rate_tag(example_rate)}_masked.csv"
        commands.append(
            {
                "dataset": name,
                "na_value": args.na_token,
                "observed_null_columns": observed_null,
                "example": (
                    f"tabjepa-impute --checkpoint artifacts/{name}/checkpoint.pt \\\n"
                    f"  --input {_relative(example_input, repo_root)} \\\n"
                    f"  --output outputs/{name}-imputed.csv"
                    + (f" \\\n  --na-value '{args.na_token}'" if args.na_token else "")
                    + (
                        f" \\\n  --observed-null-columns '{observed_null}'"
                        if observed_null
                        else ""
                    )
                ),
            }
        )

    # Merge rather than overwrite: building datasets in separate invocations (e.g.
    # a capped run for creditcard_fraud) would otherwise discard the earlier
    # entries. Existing records for the same dataset+rate are replaced.
    if not commands:
        print("\nNo dataset had maskable columns; nothing written.")
        return 1
    manifest_path = out_root / "manifest.json"
    previous: dict = {"runs": [], "commands": []}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            previous = loaded
        else:
            print(f"  {manifest_path} is not a JSON object; replacing it")
    superseded = {(entry["dataset"], entry["rate"]) for entry in manifest}
    runs = [
        entry
        for entry in previous.get("runs", [])
        if (entry.get("dataset"), entry.get("rate")) not in superseded
    ] + manifest
    rebuilt = {entry["dataset"] for entry in commands}
    merged_commands = [
        entry for entry in previous.get("commands", []) if entry.get("dataset") not in rebuilt
    ] + commands
    runs.sort(key=lambda entry: (entry["dataset"], entry["rate"]))
    merged_commands.sort(key=lambda entry: entry["dataset"])
    manifest_path.write_text(json.dumps({"runs": runs, "commands": merged_commands}, indent=2))

    print("\n" + "=" * 78)
    print("na-value / observed-null-columns per dataset")
    print("=" * 78)
    width = max(len(c["dataset"]) for c in commands)
    for entry in commands:
        na = repr(entry["na_value"]) if entry["na_value"] else "(none: cells left empty)"
        print(f"{entry['dataset']:<{width}}  --na-value {na}")
        if entry["observed_null_columns"]:
            print(
                f"{'':<{width}}  --observed-null-columns "
                f"'{entry['observed_null_columns']}'"
            )
    print(f"\nWrote {total_bytes / 1e6:,.1f} MB under {out_root}")
    print(f"Manifest: {manifest_path}")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Repository root holding configs/, data/, metadata/",
    )
    parser.add_argument(
        "--datasets", nargs="*", help="Config stems to build; default is all non-smoke configs"
    )
    parser.add_argument(
        "--rates",
        nargs="*",
        type=float,
        default=list(DEFAULT_RATES),
        help="Fractions of eligible cells to remove (default: 0.1 0.2 0.3 0.5)",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output-dir", default="data/imputation")
    parser.add_argument(
        "--na-token",
        default=SENTINEL_DEFAULT,
        help=(
            "Token written for artificially removed cells; pass '' to leave them "
            f"empty and need no --na-value at all (default: {SENTINEL_DEFAULT})"
        ),
    )
    parser.add_argument(
        "--source",
        choices=("auto", "holdout", "full"),
        default="auto",
        help="auto: use artifacts/<name>/holdout.csv when present, else the full CSV",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        help="Subsample to at most this many rows (creditcard_fraud is 284,807)",
    )
    parser.add_argument(
        "--min-observed",
        type=int,
        default=1,
        help="Minimum real values each row keeps (default: 1)",
    )
    args = parser.parse_args(argv)
    for rate in args.rates:
        if not 0.0 <= rate < 1.0:
            parser.error(f"--rates must lie in [0, 1); got {rate}")
    keys = [_rate_key(rate) for rate in args.rates]
    if len(set(keys)) != len(keys):
        # Two rates sharing a key would share a seed and a filename: the second
        # would overwrite the first and the manifest would point both at it.
        parser.error(
            f"--rates collide at 1/{RATE_PRECISION} resolution: {sorted(args.rates)}"
        )
    if args.min_observed < 0:
        parser.error("--min-observed must be nonnegative")
    return args


if __name__ == "__main__":
    raise SystemExit(build(parse_args()))
