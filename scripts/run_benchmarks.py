"""Train, generate and evaluate TabJEPA in a new private run directory."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue

import yaml

from tabjepa.benchmarks import ROWS
from tabjepa.config import run_input_path
from tabjepa.evaluation import zero_rate_mae

ROOT = Path(__file__).resolve().parents[1]


def summarize(run, results):
    columns = [
        "dataset",
        "status",
        "target_matching",
        "generation_seed",
        "rows",
        "overall",
        "retention",
        "corrected_retention",
        "zero_rate_mae",
        "target_assoc_mae",
        "detection_auc",
        "boosted_auc",
        "utility_metric",
        "real_train",
        "synthetic_train",
        "validity",
        "rejected_copies",
        "rejected_hard",
    ]
    lines = [
        "# TabJEPA predictive matching",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    with (run / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for name, status in results.items():
            row = {"dataset": name, "status": status}
            directory = run / name
            generation = directory / "synthetic.generation.json"
            if generation.exists():
                stats = json.loads(generation.read_text())
                row["target_matching"] = stats["plan"].get("target_matching", "vector")
                row["generation_seed"] = stats["seed"]
                row.update({k: stats[k] for k in ("rows", "rejected_copies", "rejected_hard")})
            evaluation = directory / "synthetic.eval.json"
            if status == "ok" and evaluation.exists():
                report = json.loads(evaluation.read_text())
                aggregate = report["aggregate"]
                utility = report["utility"] or {}
                detection = report["detection"]
                associations = report["associations"]
                row.update(
                    overall=aggregate.get(
                        "overall_quality_resampled", aggregate["overall_quality"]
                    ),
                    retention=associations["structured"]["retention"],
                    corrected_retention=associations["bias_corrected"]["retention"],
                    zero_rate_mae=zero_rate_mae(report["columns"]),
                    target_assoc_mae=associations.get("target", {}).get("mean_absolute_error"),
                    detection_auc=detection.get("resampled", {}).get(
                        "roc_auc_mean", detection.get("roc_auc")
                    ),
                    boosted_auc=detection.get("roc_auc_boosted"),
                    utility_metric=utility.get("metric"),
                    real_train=utility.get("real_train_score"),
                    synthetic_train=utility.get("candidate_train_score"),
                    validity=aggregate["constraint_validity"],
                )
            writer.writerow(row)
            values = [row.get(k) for k in columns]
            lines.append(
                "| "
                + " | ".join(
                    f"{v:.4f}" if isinstance(v, float) else str(v) if v is not None else "—"
                    for v in values
                )
                + " |"
            )
    (run / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", help="Comma-separated subset (default all registered datasets)")
    parser.add_argument("--smoke", action="store_true", help="Capped one-epoch pipeline checks")
    parser.add_argument(
        "--stage", choices=("all", "train", "sample", "postprocess", "evaluate"), default="all"
    )
    parser.add_argument(
        "--from-run", type=Path, help="Read checkpoints or saved samples from a previous run"
    )
    parser.add_argument("--out", type=Path, help="New run directory")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--gpus", help="Comma-separated CUDA indices or auto, one dataset per GPU")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--target-matching",
        choices=("auto", "vector", "logistic"),
        help="Auto (default) uses logistic scores for eligible binary targets, vectors otherwise",
    )
    parser.add_argument("--training-seed", type=int)
    parser.add_argument("--detection-repeats", type=int, default=20)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    training = args.stage in ("all", "train")
    sampling = args.stage in ("all", "sample", "postprocess")
    scoring = args.stage in ("all", "postprocess", "evaluate")
    if args.target_matching and not sampling:
        parser.error("--target-matching requires a sampling stage")
    if training == bool(args.from_run):
        parser.error("--from-run is required only for sample, postprocess and evaluate")
    if args.stage == "evaluate" and args.rows is not None:
        parser.error("Cannot change row count when rescoring")
    if not training and (args.training_seed is not None or args.smoke):
        parser.error("Training settings come from the archived run")
    if args.seed < 0 or args.detection_repeats < 1 or (args.rows is not None and args.rows < 1):
        parser.error("Use a nonnegative seed and positive rows and repeats")
    gpus = [None]
    if args.gpus:
        if args.device not in ("auto", "cuda"):
            parser.error("--gpus requires CUDA")
        if args.gpus == "auto":
            import torch

            gpus = [str(i) for i in range(torch.cuda.device_count())]
        else:
            gpus = args.gpus.split(",")
        if not gpus or len(set(gpus)) != len(gpus) or not all(g.isdigit() for g in gpus):
            parser.error("Expected distinct CUDA indices")
        args.device = "cuda"
    parent = args.from_run.expanduser().resolve() if args.from_run else None
    if parent and not (parent / "run.json").is_file():
        parser.error("--from-run must identify a benchmark with run.json")
    previous = json.loads((parent / "run.json").read_text()) if parent else {}
    target_matching = args.target_matching or "auto"
    if args.stage == "evaluate":
        target_matching = previous.get("target_matching", "vector")
    names = (
        args.datasets.split(",") if args.datasets is not None else list(previous.get("rows", ROWS))
    )
    if len(set(names)) != len(names) or not names or set(names) - ROWS.keys():
        parser.error("Expected distinct datasets from " + ", ".join(ROWS))
    smoke = previous.get("smoke", args.smoke)
    home = ROOT / "artifacts" / ("smoke-runs" if smoke else "runs")
    run = (
        (args.out or home / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
        .expanduser()
        .resolve()
    )
    if not args.dry_run and (run.exists() or parent and run.is_relative_to(parent)):
        parser.error("Choose a new --out directory outside the source run")
    jobs = Queue()
    budgets = {}
    for name in names:
        directory = run / name
        archived = parent / name if parent else directory
        config = (
            archived / "config.yaml"
            if parent
            else ROOT / "configs" / (name + ("-smoke" if smoke else "") + ".yaml")
        )
        if not config.is_file():
            parser.error(f"Missing config {config}")
        settings = yaml.safe_load(config.read_text())
        source = run_input_path(ROOT / settings["data"]["csv_path"], parent or run)
        metadata = (
            archived / "metadata.yaml" if parent else ROOT / settings["data"]["metadata_path"]
        )
        checkpoint = archived / settings["output"]["checkpoint_name"]
        holdout = archived / "holdout.csv"
        output = directory / "synthetic.csv"
        inputs = [source, metadata]
        if parent:
            inputs.append(checkpoint)
            if scoring:
                inputs.append(holdout)
            if not sampling:
                inputs.extend([archived / output.name, archived / "synthetic.generation.json"])
        for path in inputs:
            if not path.is_file():
                parser.error(f"Missing input {path}")
        budgets[name] = args.rows or previous.get("rows", {}).get(
            name, 200 if smoke else ROWS[name]
        )
        commands = []
        if training:
            command = [
                "train",
                "--config",
                config,
                "--output-directory",
                directory,
                "--device",
                args.device,
            ]
            if args.training_seed is not None:
                command += ["--training-seed", args.training_seed]
            commands.append(command)
        common = [
            "--checkpoint",
            directory / checkpoint.name,
            "--metadata",
            directory / "metadata.yaml",
            "--source-csv",
            source,
            "--seed",
            args.seed,
        ]
        if sampling:
            commands.append(
                [
                    "sample",
                    *common,
                    "--rows",
                    budgets[name],
                    "--device",
                    args.device,
                    "--output",
                    output,
                    "--target-matching",
                    target_matching,
                ]
            )
        if scoring:
            commands.append(
                [
                    "evaluate",
                    *common,
                    "--real",
                    directory / "holdout.csv",
                    "--generated",
                    output,
                    "--detection-repeats",
                    args.detection_repeats,
                    "--output",
                    directory / "synthetic.eval.json",
                ]
            )
        jobs.put((name, commands, metadata, checkpoint, holdout))
    print(f"Run directory {run}", flush=True)
    if args.dry_run:
        for name, commands, *_ in jobs.queue:
            for module, *cmd in commands:
                print(shlex.join([f"tabjepa-{module}", *map(str, cmd)]))
        return
    run.mkdir(parents=True, exist_ok=False)
    home.mkdir(parents=True, exist_ok=True)
    manifest = {
        **vars(args),
        "target_matching": target_matching,
        "smoke": smoke,
        "rows": budgets,
        "from_run": parent,
        "method": "matching",
        "repo_root": ROOT,
    }
    (run / "run.json").write_text(json.dumps(manifest, default=str, indent=2) + "\n")
    link = home / f".latest-{os.getpid()}"
    link.symlink_to(run, target_is_directory=True)
    link.replace(home / "latest")
    results = {}
    lock = threading.Lock()
    stop = threading.Event()

    def log(message):
        print(message, flush=True)
        with (run / "run.log").open("a") as handle:
            print(message, file=handle)

    def worker(gpu):
        env = os.environ.copy()
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        while not stop.is_set():
            try:
                name, commands, metadata, checkpoint, holdout = jobs.get_nowait()
            except Empty:
                return
            directory = run / name
            directory.mkdir()
            stage = "prepare"
            try:
                shutil.copy2(metadata, directory / "metadata.yaml")
                if parent:
                    for file in [checkpoint, checkpoint.with_name("config.yaml"), holdout]:
                        if file.is_file():
                            shutil.copy2(file, directory / file.name)
                    if not sampling:
                        for file in ("synthetic.csv", "synthetic.generation.json"):
                            shutil.copy2(parent / name / file, directory / file)
                with (directory / "run.log").open("w") as handle:
                    for stage, *command in commands:
                        with lock:
                            log(f"{name} {stage}")
                        cmd = [sys.executable, "-u", "-m", f"tabjepa.{stage}", *map(str, command)]
                        print(shlex.join(cmd), file=handle, flush=True)
                        subprocess.run(
                            cmd,
                            cwd=ROOT,
                            env=env,
                            stdout=handle,
                            stderr=subprocess.STDOUT,
                            check=True,
                        )
                status = "ok"
            except (OSError, subprocess.CalledProcessError) as exc:
                status = f"{stage} failed"
                with lock:
                    log(f"{name} {exc}. See {directory / 'run.log'}")
                if args.fail_fast:
                    stop.set()
            with lock:
                results[name] = status
                summarize(run, results)
                log(f"{name} {status}")

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker, gpus))
    if any(v != "ok" for v in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
