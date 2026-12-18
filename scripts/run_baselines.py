"""Fit, sample and score third-party models against an archived benchmark run."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = {"ctgan": ".venv-ctgan", "tabularargn": ".venv-argn", "tabsyn": ".venv-tabsyn"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/runs/latest")
    parser.add_argument(
        "--models", default="ctgan,tabularargn", help="Comma-separated ctgan,tabularargn,tabsyn"
    )
    parser.add_argument("--datasets", help="Comma-separated subset of the run")
    parser.add_argument("--tabsyn-root", type=Path, help="Dedicated TabSyn checkout for training")
    parser.add_argument(
        "--reuse",
        type=Path,
        help="Re-score <dir>/<model>/<dataset>.csv at the run budget, without fitting",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    if not (run / "run.json").is_file():
        parser.error("Pass --run pointing to a completed TabJEPA benchmark directory")
    manifest = json.loads((run / "run.json").read_text())
    names = args.datasets.split(",") if args.datasets else list(manifest["rows"])
    models = args.models.split(",")
    if (
        set(models) - ENVIRONMENTS.keys()
        or set(names) - manifest["rows"].keys()
        or len(set(names)) != len(names)
        or len(set(models)) != len(models)
    ):
        parser.error("Use distinct registered model and run dataset names")
    if "tabsyn" in models and not args.reuse:
        if not args.tabsyn_root or not (args.tabsyn_root / "process_dataset.py").is_file():
            parser.error("TabSyn training requires --tabsyn-root pointing to its own checkout")
        clone = args.tabsyn_root.resolve()
    output = (
        args.out
        or ROOT / "artifacts/baselines" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    ).resolve()
    env = {**os.environ, "TABJEPA_RUN": str(run), "TABJEPA_BASELINE_OUT": str(output)}
    print(f"Baseline results {output}", flush=True)
    for name in names:
        for file in ("holdout.csv", "metadata.yaml", "config.yaml", "checkpoint.pt"):
            if not (run / name / file).is_file():
                parser.error(f"Missing {run / name / file}")
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=False)
        (output / "run.json").write_text(
            json.dumps(
                {"run": run, "models": models, "datasets": names, "reused": args.reuse},
                default=str,
                indent=2,
            )
            + "\n"
        )

    def execute(*cmd, cwd=ROOT, timeout=None):
        print(shlex.join(list(map(str, cmd))), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, env=env, cwd=cwd, check=True, timeout=timeout)

    failed = []
    for model in models:
        python = ROOT / ENVIRONMENTS[model] / "bin/python"
        for name in names:
            destination = output / model / f"{name}.csv"
            count = manifest["rows"][name]
            dataset = ["--dataset", name]
            try:
                if args.reuse:
                    saved = args.reuse / model / destination.name
                    print(f"Using {count} rows from {saved}")
                    if not args.dry_run:
                        frame = pd.read_csv(saved, dtype=str, keep_default_na=False)
                        if len(frame) < count:
                            raise ValueError(f"Only {len(frame)} rows in {saved}")
                        if len(frame) > count:
                            frame = frame.sample(count, random_state=manifest["seed"])
                        destination.parent.mkdir(exist_ok=True)
                        frame.to_csv(destination, index=False)
                elif model == "tabsyn":
                    execute(
                        python,
                        "-m",
                        "baselines.tabsyn.prepare_tabsyn",
                        *dataset,
                        "--tabsyn-root",
                        clone,
                        "--force",
                    )
                    execute(
                        python, "process_dataset.py", "--dataname", name, cwd=clone, timeout=600
                    )
                    for method in ("vae", "tabsyn"):
                        execute(
                            python,
                            "main.py",
                            "--dataname",
                            name,
                            "--method",
                            method,
                            "--mode",
                            "train",
                            cwd=clone,
                        )
                    execute(
                        python,
                        "-m",
                        "baselines.tabsyn.sample_tabsyn",
                        *dataset,
                        "--tabsyn-root",
                        clone,
                        "--rows",
                        str(count),
                        "--no-evaluate",
                    )
                else:
                    for stage in ("train", "sample"):
                        execute(
                            python,
                            "-m",
                            f"baselines.{model}.run_{model}",
                            *dataset,
                            "--stage",
                            stage,
                            "--rows",
                            str(count),
                        )
                # Always score in the main environment to keep sklearn and pandas identical.
                execute(
                    sys.executable,
                    "-m",
                    "baselines.common.evaluate",
                    *dataset,
                    "--method",
                    model,
                    "--generated",
                    destination,
                    "--seed",
                    str(manifest["seed"]),
                    "--detection-repeats",
                    str(manifest["detection_repeats"]),
                    "--expected-rows",
                    str(count),
                )
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"{model}/{name} failed. {error}", file=sys.stderr)
                failed.append(f"{model}/{name}")
    if failed:
        raise SystemExit("Failed jobs: " + ", ".join(failed))


if __name__ == "__main__":
    main()
