"""Train TabJEPA from a CSV file and dataset metadata."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from tabjepa import console
from tabjepa.checkpoint import save_checkpoint, source_sha256
from tabjepa.config import dataset_config, load_config, project_path
from tabjepa.data.csv_loader import load_csv_dataset
from tabjepa.data.dataset import TabularTensorDataset
from tabjepa.data.metadata import load_metadata
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.device import (
    available_devices,
    configure_determinism,
    configure_matmul_precision,
    resolve_device,
    seed_everything,
)
from tabjepa.masking import MaskingConfig, MaskSampler
from tabjepa.matching import resolve_plan
from tabjepa.models.model import RepresentationModel
from tabjepa.relationships import learn_relationship_matrix


def _split_indices(
    rows: int,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split into train, validation (model selection), and test (reporting).

    Early stopping and best-epoch restore consume the validation split, so any
    number computed on it is optimistically biased -- it is the split the run was
    steered toward. The test split is never touched during training and is what
    ``holdout.csv`` contains.

    """
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("Split fractions must lie strictly between zero and one")
    generator = np.random.default_rng(seed)
    indices = generator.permutation(rows)
    test_rows = max(1, int(rows * test_fraction))
    validation_rows = max(1, int(rows * validation_fraction))
    if test_rows + validation_rows >= rows:
        raise ValueError(
            f"validation_fraction + test_fraction leave no training rows for {rows} rows"
        )
    return (
        indices[test_rows + validation_rows :],
        indices[test_rows : test_rows + validation_rows],
        indices[:test_rows],
    )


def _limit(indices: np.ndarray, maximum: int | None) -> np.ndarray:
    return indices if maximum is None else indices[: int(maximum)]


def _collate_batch(
    batch: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass through the already-collated batch from ``__getitems__``.

    A guard rather than a lambda: if a future PyTorch stops calling
    ``__getitems__`` the fetcher would hand over a list of per-row tuples, and
    silently training on a mis-shaped batch is worse than failing here.
    """

    if not (
        isinstance(batch, tuple)
        and len(batch) == 2
        and all(isinstance(item, torch.Tensor) for item in batch)
    ):
        raise TypeError(
            "expected a pre-collated (values, states) batch from "
            "TabularTensorDataset.__getitems__; got "
            f"{type(batch).__name__}. This PyTorch build may not use __getitems__."
        )
    return batch


def _loader(
    encoded: EncodedTable,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        TabularTensorDataset(encoded),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=_collate_batch,
    )


@dataclass(frozen=True)
class ValidationSet:
    """Fixed curriculum and all-hidden masks for reproducible model selection."""

    loader: DataLoader
    masks: tuple[torch.Tensor, ...]
    unconditional_masks: tuple[torch.Tensor, ...]


def _build_validation_set(
    loader: DataLoader,
    mask_sampler: MaskSampler,
    seed: int,
) -> ValidationSet:
    """Materialize both mask regimes once, from a dedicated generator.

    Masks are drawn on CPU and moved to the training device by ``validate``.
    A CPU generator behaves identically on every backend, which a CUDA or MPS
    generator is not guaranteed to do.
    """

    generator = torch.Generator()
    generator.manual_seed(seed)
    curriculum = tuple(mask_sampler.sample(values, generator=generator) for values, _ in loader)
    unconditional = tuple(torch.ones_like(mask) for mask in curriculum)
    return ValidationSet(
        loader=loader,
        masks=curriculum,
        unconditional_masks=unconditional,
    )


def _optimizer(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """AdamW with weight decay applied only where it belongs.

    Decaying LayerNorm gains, biases and embedding tables is not regularization, it is
    a pull toward zero on parameters whose scale is meaningful. Standard practice is to
    exclude anything with fewer than two dimensions, plus the embedding tables --
    which on a 192-dim model is a real if modest drag at ``weight_decay: 0.01``.
    """

    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, parameter in named_parameters:
        if not parameter.requires_grad:
            continue
        lowered = name.lower()
        excluded = parameter.ndim < 2 or "embedding" in lowered or "token" in lowered
        (no_decay if excluded else decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
    )


class _Schedule:
    """Warmup, then either a budget-shaped cosine or a plateau-triggered anneal."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        steps_per_epoch: int,
        max_epochs: int,
        config: dict,
        anneal_epochs: int = 0,
    ):
        self.mode = str(config.get("lr_schedule", "cosine"))
        if self.mode not in {"cosine", "plateau_anneal"}:
            raise ValueError("lr_schedule must be 'cosine' or 'plateau_anneal'")
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.max_epochs = max(1, int(max_epochs))
        self.anneal_epochs = int(anneal_epochs)
        if self.mode == "plateau_anneal":
            if self.anneal_epochs <= 0:
                raise ValueError("plateau_anneal requires a positive *_anneal_epochs")
            if self.anneal_epochs >= self.max_epochs:
                raise ValueError("*_anneal_epochs must be smaller than the stage's epoch budget")
        total_steps = self.steps_per_epoch * self.max_epochs
        self.warmup = max(1, int(total_steps * float(config.get("warmup_fraction", 0.03))))
        if self.mode == "plateau_anneal":
            # Warmup is a fraction of the *anneal*, not of a budget that may never be
            # reached; the budget-shaped fraction would make it a function of a guess.
            self.warmup = max(1, int(self.anneal_epochs * self.steps_per_epoch * 0.15))
        self.floor = float(config.get("min_lr_fraction", 0.05))
        self.total_steps = total_steps
        self.step_count = 0
        self.anneal_start: int | None = None
        self.anneal_reason = ""
        self._scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._factor)

    def _cosine(self, progress: float) -> float:
        return self.floor + (1.0 - self.floor) * 0.5 * (
            1.0 + math.cos(math.pi * min(1.0, progress))
        )

    def _factor(self, step: int) -> float:
        if step < self.warmup:
            return (step + 1) / self.warmup
        if self.mode == "cosine":
            return self._cosine((step - self.warmup) / max(1, self.total_steps - self.warmup))
        if self.anneal_start is None or step < self.anneal_start:
            return 1.0
        return self._cosine((step - self.anneal_start) / max(1, self.anneal_steps))

    @property
    def anneal_steps(self) -> int:
        return self.anneal_epochs * self.steps_per_epoch

    @property
    def annealing(self) -> bool:
        return self.anneal_start is not None

    @property
    def finished(self) -> bool:
        return self.annealing and self.step_count >= self.anneal_start + self.anneal_steps

    def step(self) -> None:
        self._scheduler.step()
        self.step_count += 1

    def control(self, stage: str, epoch: int, stalled: bool) -> bool:
        """Decide, after an epoch's evaluation, whether the stage should stop.

        Under ``cosine`` this is the old rule: stop when ``stalled``. Under
        ``plateau_anneal`` a stall starts the anneal instead, the anneal is also
        started when the remaining budget is exactly one anneal, and the stage stops
        once the anneal has run its course.
        """

        if self.mode == "cosine":
            return stalled
        if not self.annealing:
            reason = (
                "plateau"
                if stalled
                else ("budget" if epoch >= self.max_epochs - self.anneal_epochs else "")
            )
            if reason:
                self.anneal_start = self.step_count
                self.anneal_reason = reason
                console.event(
                    f"{stage}: learning-rate anneal begins at epoch {epoch + 1} "
                    f"({self.anneal_epochs} epochs, reason: {reason})"
                )
                console.record(
                    event="anneal_begins",
                    stage=stage,
                    epoch=epoch + 1,
                    anneal_epochs=self.anneal_epochs,
                    reason=reason,
                )
            return False
        return self.finished


class _BestWeights:
    """Track the best validation score for one stage and hold its weights.

    Weights are snapshotted to CPU so a long run does not accumulate a second
    copy of the model in device memory.
    """

    def __init__(self, model: RepresentationModel, patience: int):
        self.model = model
        self.patience = patience
        self.best_score = math.inf
        self.best_epoch = 0
        self._state: dict[str, torch.Tensor] | None = None
        self._stale_epochs = 0

    def update(self, score: float, epoch: int) -> bool:
        """Record a score; return ``True`` when the stage should stop early."""

        if not math.isfinite(score):
            raise ValueError("Non-finite validation score")
        if score < self.best_score:
            self.best_score = score
            self.best_epoch = epoch
            self._state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in self.model.state_dict().items()
            }
            self._stale_epochs = 0
            return False
        self._stale_epochs += 1
        return self.patience > 0 and self._stale_epochs >= self.patience

    def restore(self) -> None:
        if self._state is not None:
            self.model.load_state_dict(self._state)


def _decode_weights(config: dict) -> tuple[float, float]:
    """Weights for the numeric and categorical reconstruction terms.

    They are separate knobs because they are separate likelihood families. Both
    default to ``lambda_decode``, which is now a defensible default: the numeric
    head evaluates a discretized probability rather than a continuous density, so
    both terms are non-negative and measured in nats. Note the total decode weight
    is the *sum* of the two, so it is roughly twice what a single ``lambda_decode``
    applied to a pooled column mean used to contribute -- rebalance here rather
    than by editing the loss if that matters.
    """

    base = float(config["lambda_decode"])
    return (
        float(config.get("lambda_decode_numeric", base)),
        float(config.get("lambda_decode_categorical", base)),
    )


def _weighted_representation_loss(losses: dict[str, torch.Tensor], config: dict) -> torch.Tensor:
    """The representation *training* objective. See ``_generation_score`` for selection."""

    numeric_weight, categorical_weight = _decode_weights(config)
    return (
        float(config["lambda_jepa"]) * losses["jepa"]
        + numeric_weight * losses["decode_numeric"]
        + categorical_weight * losses["decode_categorical"]
        + float(config["lambda_missing"]) * losses["missing"]
        + float(config.get("lambda_constraint", 0.0)) * losses["constraint"]
    )


def _generation_score(metrics: dict[str, float], config: dict) -> float:
    """Reconstruction score. Minimizing embedding error alone rewards collapse."""
    numeric_weight, categorical_weight = _decode_weights(config)
    return (
        numeric_weight * metrics["decode_numeric_uncond"]
        + categorical_weight * metrics["decode_categorical_uncond"]
        + numeric_weight * float(metrics.get("target_decode_numeric", 0.0))
        + categorical_weight * float(metrics.get("target_decode_categorical", 0.0))
        + float(config["lambda_missing"]) * metrics["missing_uncond"]
        + float(config.get("lambda_constraint", 0.0)) * metrics["constraint_uncond"]
    )


def _average(metrics: list[dict[str, float]]) -> dict[str, float]:
    if not metrics:
        return {}
    return {key: float(np.mean([item[key] for item in metrics])) for key in metrics[0]}


class _StageReport:
    """Console and ``metrics.jsonl`` output for one training stage.

    The console gets a header, a live per-batch progress bar on a terminal, one table
    row per epoch (selected columns only, best epoch starred) and a closing summary.
    The complete train/validation metric dictionaries -- everything the old
    ``key=value`` lines carried -- go to ``metrics.jsonl``, and also to the console
    under each row with ``--verbose``.
    """

    def __init__(
        self,
        stage: str,
        title: str,
        epochs: int,
        batches: int,
        columns: tuple[console.Column, ...],
        legend: str,
    ):
        self.stage = stage
        self.title = title
        self.epochs = epochs
        self.batches = batches
        self.started = time.monotonic()
        dot = console.glyph("dot")
        console.header(
            title,
            f"up to {epochs} epoch{'' if epochs == 1 else 's'} {dot} "
            f"{batches:,} batch{'' if batches == 1 else 'es'}/epoch",
        )
        console.note(legend)
        self.table = console.EpochTable(columns, epochs)

    def progress(self, epoch: int) -> console.Progress:
        # Off a terminal, a line only for epochs slow enough that a log reader would
        # otherwise wonder whether the run is alive.
        return console.Progress(
            self.batches,
            f"{self.stage} {epoch}/{self.epochs}",
            unit="batch",
            plain_every=60.0,
        )

    def epoch(
        self,
        epoch: int,
        seconds: float | None,
        optimizer: torch.optim.Optimizer | None,
        cells: dict[str, object],
        score: float | None,
        best: _BestWeights,
        training: dict[str, float],
        validation: dict[str, float],
        *,
        marker: str = "",
        extra: dict[str, dict[str, float]] | None = None,
        improved: bool | None = None,
    ) -> None:
        lr = optimizer.param_groups[0]["lr"] if optimizer is not None else None
        if improved is None:
            improved = best.best_epoch == epoch
        self.table.row(epoch, seconds, lr, cells, score, best.best_epoch, improved, marker)
        groups = [("train", training), ("validation", validation), *(extra or {}).items()]
        if console.verbose():
            console.metric_block(groups)
        console.record(
            stage=self.stage,
            epoch=epoch,
            epochs=self.epochs,
            seconds=seconds,
            lr=lr,
            score=score,
            best_epoch=best.best_epoch,
            best_score=best.best_score,
            improved=improved,
            train=training,
            validation=validation,
            **(extra or {}),
        )

    def stopped(self, epoch: int, best_epoch: int, schedule: _Schedule, patience: str) -> None:
        if schedule.mode == "plateau_anneal":
            reason = f"anneal finished (started on {schedule.anneal_reason or 'n/a'})"
        else:
            reason = f"no improvement for {patience}"
        console.event(f"stopping early at epoch {epoch}: {reason}")
        console.record(
            event="early_stop",
            stage=self.stage,
            epoch=epoch,
            best_epoch=best_epoch,
            schedule=schedule.mode,
            reason=reason,
        )

    def finish(self, best: _BestWeights, **summary: object) -> None:
        elapsed = time.monotonic() - self.started
        dot = console.glyph("dot")
        score = console.number(best.best_score) if math.isfinite(best.best_score) else "n/a"
        details = "".join(f" {dot} {key} {value}" for key, value in summary.items())
        console.success(
            f"{self.title} finished in {console.duration(elapsed)} {dot} best epoch "
            f"{best.best_epoch}/{self.epochs} {dot} score {score}{details}"
        )
        _STAGE_RESULTS.append((self.title, best.best_epoch, self.epochs, best.best_score, elapsed))
        console.record(
            event="stage_finished",
            stage=self.stage,
            seconds=elapsed,
            best_epoch=best.best_epoch,
            best_score=best.best_score,
            **summary,
        )


# (title, best_epoch, epochs, best_score, seconds) for the end-of-run summary.
_STAGE_RESULTS: list[tuple[str, int, int, float, float]] = []


def _legend(score: str = "selection score", *extra: str) -> str:
    parts = [
        "train = mean training loss, every other column is on validation",
        f"score = {score} (lower is better)",
        *extra,
    ]
    return "; ".join(parts)


def train_representation(
    model: RepresentationModel,
    loader: DataLoader,
    mask_sampler: MaskSampler,
    device: torch.device,
    config: dict,
    validation: ValidationSet,
) -> None:
    epochs = int(config["representation_epochs"])
    if epochs <= 0:
        raise ValueError("representation_epochs must be positive")
    trained_modules = (
        model.jepa.online_tokenizer,
        model.jepa.online_encoder,
        model.jepa.predictor,
        model.decoder,
    ) + tuple(
        module for module in (model.predictor_decoder, model.clean_decoder) if module is not None
    )
    parameters = [parameter for module in trained_modules for parameter in module.parameters()]
    optimizer = _optimizer(
        chain.from_iterable(module.named_parameters() for module in trained_modules),
        float(config["learning_rate"]),
        float(config["weight_decay"]),
    )
    total_steps = max(1, epochs * len(loader))
    schedule = _Schedule(
        optimizer,
        len(loader),
        epochs,
        config,
        anneal_epochs=int(config.get("representation_anneal_epochs", 0)),
    )
    patience = int(config.get("early_stopping_patience", 0))
    best = _BestWeights(model, patience)
    report = _StageReport(
        "representation",
        "Representation",
        epochs,
        len(loader),
        (
            console.Column("train"),
            console.Column("jepa", priority=3),
            console.Column("tgt_num"),
            console.Column("tgt_cat"),
            console.Column("unc_num", priority=2),
            console.Column("unc_cat", priority=2),
            console.Column("rank", "f1", width=6, priority=1),
        ),
        _legend(
            "selection score",
            "tgt_*/unc_* = decode NLL from target / unconditional embeddings",
            "rank = target effective rank (collapse check)",
        ),
    )
    completed_steps = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_metrics: list[dict[str, float]] = []
        running = 0.0
        started = time.monotonic()
        with report.progress(epoch) as bar:
            for values, states in loader:
                values, states = values.to(device), states.to(device)
                target_mask = mask_sampler.sample(values)
                losses = model.representation_losses(values, states, target_mask)
                total = _weighted_representation_loss(losses, config)
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(parameters, float(config["gradient_clip_norm"]))
                optimizer.step()
                schedule.step()
                progress = completed_steps / total_steps
                cosine = 0.5 - 0.5 * math.cos(math.pi * progress)
                momentum = (
                    float(config["ema_start"])
                    + (float(config["ema_end"]) - float(config["ema_start"])) * cosine
                )
                model.jepa.update_target(momentum)
                completed_steps += 1
                epoch_metrics.append(
                    {name: float(value.detach().cpu()) for name, value in losses.items()}
                )
                running += float(total.detach().cpu())
                bar.advance(loss=running / len(epoch_metrics))
            bar.update(status="validating")
            metrics = validate(model, validation, device)
        score = _generation_score(metrics, config)
        exhausted = best.update(score, epoch)
        training = _average(epoch_metrics)
        training_total = running / max(1, len(epoch_metrics))
        report.epoch(
            epoch,
            time.monotonic() - started,
            optimizer,
            {
                "train": training_total,
                "jepa": training.get("jepa"),
                "tgt_num": metrics.get("target_decode_numeric"),
                "tgt_cat": metrics.get("target_decode_categorical"),
                "unc_num": metrics.get("decode_numeric_uncond"),
                "unc_cat": metrics.get("decode_categorical_uncond"),
                "rank": metrics.get("target_rank"),
            },
            score,
            best,
            {"total": training_total, **training},
            metrics,
        )
        if schedule.control("representation", epoch, exhausted):
            report.stopped(epoch, best.best_epoch, schedule, f"{patience} epochs")
            break
    best.restore()
    report.finish(best)


@torch.no_grad()
def _score_masks(
    model: RepresentationModel,
    validation: ValidationSet,
    masks: tuple[torch.Tensor, ...],
    device: torch.device,
    diagnostics: bool = False,
) -> dict[str, float]:
    metrics: list[dict[str, float]] = []
    for (values, states), mask in zip(validation.loader, masks, strict=True):
        values, states = values.to(device), states.to(device)
        target_mask = mask.to(device)
        losses = model.representation_losses(values, states, target_mask, diagnostics=diagnostics)
        metrics.append({name: float(value.cpu()) for name, value in losses.items()})
    return _average(metrics)


@torch.no_grad()
def validate(
    model: RepresentationModel,
    validation: ValidationSet,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    metrics = _score_masks(model, validation, validation.masks, device, diagnostics=True)
    unconditional = _score_masks(model, validation, validation.unconditional_masks, device)
    for name in (
        "decode_numeric",
        "decode_categorical",
        "missing",
        "constraint",
    ):
        metrics[f"{name}_uncond"] = unconditional[name]
    return metrics


def _device_summary(device: torch.device, precision: object, deterministic: object) -> str:
    dot = console.glyph("dot")
    available = ", ".join(
        f"{name} {'yes' if ok else 'no'}" for name, ok in available_devices().items()
    )
    return (
        f"{console.paint(str(device), 'bold')}  ({available}) {dot} matmul {precision} "
        f"{dot} deterministic {'on' if deterministic else 'off'}"
    )


def _run_summary(rows: list[tuple[str, object]]) -> None:
    """The closing block: what each stage selected, then where the artifacts are."""

    dot = console.glyph("dot")
    stages = [
        (
            title.lower(),
            (
                f"best epoch {best_epoch}/{epochs} {dot} score "
                f"{console.number(score) if math.isfinite(score) else 'n/a'} {dot} "
                f"{console.duration(seconds)}"
            ),
        )
        for title, best_epoch, epochs, score, seconds in _STAGE_RESULTS
    ]
    console.fields(stages + rows)


def run(config: dict) -> Path:
    _STAGE_RESULTS.clear()
    started = time.monotonic()
    try:
        return _run(config, started)
    finally:
        console.close_metrics_log()


def _run(config: dict, started: float) -> Path:
    config = deepcopy(config)
    if "sampling" in config or any(
        key.startswith(("flow_", "joint_", "association_"))
        or key in {"lambda_flow", "lambda_association"}
        for section in (config, config["training"], config["model"])
        for key in section
    ):
        raise ValueError("Obsolete recipe. Use a matching config and retrain.")
    dot = console.glyph("dot")
    seed = int(config.get("seed", 17))
    training_seed = int(config["training"].get("seed", seed))
    seed_everything(training_seed)
    device = resolve_device(config.get("device", "auto"))
    precision = configure_matmul_precision(config.get("float32_matmul_precision"))
    deterministic = configure_determinism(bool(config.get("deterministic", False)))

    data_config = config["data"]
    csv_path = project_path(data_config["csv_path"], config)
    console.header("TabJEPA training", csv_path.name)
    console.note("loading data and fitting the preprocessor...")
    metadata_path = project_path(data_config["metadata_path"], config)
    dataset_metadata = load_metadata(metadata_path)
    source_hash = source_sha256(csv_path)
    frame = load_csv_dataset(csv_path, dataset_metadata)
    validation_fraction = float(data_config["validation_fraction"])
    # A config written before the three-way split gets a test set the same size as
    # its validation set rather than silently keeping a holdout that model selection
    # has already seen.
    test_fraction = float(data_config.get("test_fraction", validation_fraction))
    train_indices, validation_indices, test_indices = _split_indices(
        len(frame), validation_fraction, test_fraction, seed
    )
    train_indices = _limit(train_indices, data_config.get("max_train_rows"))
    validation_indices = _limit(validation_indices, data_config.get("max_validation_rows"))
    test_indices = _limit(test_indices, data_config.get("max_test_rows"))
    train_frame = frame.iloc[train_indices].reset_index(drop=True)
    validation_frame = frame.iloc[validation_indices].reset_index(drop=True)
    test_frame = frame.iloc[test_indices].reset_index(drop=True)
    schema = dataset_metadata.schema
    plan = resolve_plan(schema, train_frame, config.get("matching", {}))
    config["matching"] = plan
    data_config.update(csv_path=str(csv_path), metadata_path=str(metadata_path))
    preprocessor = TabularPreprocessor(
        schema, atom_runs=bool(data_config.get("numeric_atom_runs", False))
    ).fit(train_frame)
    train_encoded = preprocessor.transform(train_frame)
    validation_encoded = preprocessor.transform(validation_frame)
    relationship_matrix = learn_relationship_matrix(
        train_encoded, schema, top_k=int(data_config["relationship_top_k"])
    )
    derived = preprocessor.derived_columns()
    rejected = preprocessor.rejected_derived_columns()

    train_loader = _loader(
        train_encoded,
        batch_size=int(data_config["batch_size"]),
        shuffle=True,
        num_workers=int(data_config.get("num_workers", 0)),
    )
    validation_loader = _loader(
        validation_encoded,
        batch_size=int(data_config["batch_size"]),
        shuffle=False,
        num_workers=int(data_config.get("num_workers", 0)),
    )
    mask_sampler = MaskSampler(
        schema, MaskingConfig(**config["masking"]), preprocessor, plan["blocks"]
    )
    relationship_tensor = torch.from_numpy(relationship_matrix)
    model = RepresentationModel(schema, preprocessor, relationship_tensor, config["model"]).to(
        device
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    output_config = config["output"]
    output_directory = project_path(output_config["directory"], config)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_config["directory"] = str(output_directory)
    if Path(output_config["checkpoint_name"]).name != output_config[
        "checkpoint_name"
    ] or output_config["checkpoint_name"] in {
        "holdout.csv",
        "metrics.jsonl",
        "config.yaml",
        "metadata.yaml",
    }:
        raise ValueError("Choose a checkpoint file name separate from the run inputs")
    if {csv_path, metadata_path}.intersection(
        output_directory / name
        for name in (
            "holdout.csv",
            "metrics.jsonl",
            "config.yaml",
            output_config["checkpoint_name"],
        )
    ):
        raise ValueError("Training would overwrite an input")
    # Written before training so the holdout survives an interrupted run. Evaluate
    # against this file, never against the source CSV: the model has seen the rest.
    # These are the *test* rows -- no epoch was selected on them, no weight restored
    # because of them. The validation split, which model selection did steer toward,
    # is deliberately not written here.
    holdout_path = output_directory / "holdout.csv"
    test_frame.to_csv(holdout_path, index=False)
    metrics_path = console.open_metrics_log(output_directory / "metrics.jsonl")

    training_config = config["training"]
    with (output_directory / "config.yaml").open("w") as handle:
        yaml.safe_dump(
            {k: v for k, v in config.items() if not k.startswith("_")}, handle, sort_keys=False
        )
    console.fields(
        [
            ("dataset", f"{schema.name} {dot} {len(schema.features)} columns"),
            (
                "rows",
                (
                    f"{len(train_frame):,} train {dot} {len(validation_frame):,} validation "
                    f"{dot} {len(test_frame):,} test (holdout)"
                ),
            ),
            ("device", _device_summary(device, precision, deterministic)),
            ("model", f"{parameter_count:,} parameters"),
            ("matching blocks", len(plan["blocks"])),
            ("seeds", f"split {seed} {dot} training {training_seed}"),
            (
                "derived",
                ", ".join(
                    f"{column} {console.glyph('arrow')} {source}"
                    for column, source in derived.items()
                )
                if derived
                else None,
            ),
            ("output", output_directory),
            ("metrics log", metrics_path),
        ]
    )
    if rejected:
        # The metadata claims a functional dependency the training data does not
        # support. Rebuilding the column would destroy information, so it is left to
        # the model -- but the disagreement is worth knowing about.
        formatted = ", ".join(f"{name} ({rate:.1%} agreement)" for name, rate in rejected.items())
        console.warning(
            f"derived_from is not deterministic in the training data, so these "
            f"columns are modelled instead of rebuilt: {formatted}"
        )
    console.record(
        event="run_started",
        dataset=schema.name,
        columns=len(schema.features),
        train_rows=len(train_frame),
        validation_rows=len(validation_frame),
        test_rows=len(test_frame),
        device=str(device),
        parameters=parameter_count,
        seed=seed,
        training_seed=training_seed,
        output=str(output_directory),
        derived=derived or {},
        rejected_derived=rejected or {},
    )
    validation = _build_validation_set(validation_loader, mask_sampler, seed)
    train_representation(model, train_loader, mask_sampler, device, training_config, validation)
    final_metrics = validate(model, validation, device)
    console.record(event="final_validation", validation=final_metrics)
    checkpoint_path = output_directory / output_config["checkpoint_name"]
    split = {
        "seed": seed,
        "train_indices": [int(index) for index in train_indices],
        "validation_indices": [int(index) for index in validation_indices],
        "test_indices": [int(index) for index in test_indices],
        "holdout_csv": str(holdout_path),
        "source_csv": str(csv_path),
        "source_rows": len(frame),
        "source_sha256": source_hash,
        "metadata_sha256": source_sha256(metadata_path),
    }
    save_checkpoint(checkpoint_path, model, preprocessor, relationship_matrix, config, split=split)
    elapsed = time.monotonic() - started
    console.header("Training complete", console.duration(elapsed))
    _run_summary(
        [("checkpoint", checkpoint_path), ("holdout", holdout_path), ("metrics log", metrics_path)]
    )
    console.record(event="run_finished", seconds=elapsed, checkpoint=str(checkpoint_path))
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Dataset config YAML (uses defaults when omitted)")
    parser.add_argument("--csv-path", help="Path to the dataset CSV (required without --config)")
    parser.add_argument(
        "--metadata-path", help="Path to the dataset metadata YAML (required without --config)"
    )
    parser.add_argument("--output-directory", help="Override the training artifact directory")
    parser.add_argument(
        "--training-seed",
        type=int,
        help="Override training randomness while preserving the config split/validation seed",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print every train/validation metric under each epoch row "
        "(they are always written to <output>/metrics.jsonl)",
    )
    args = parser.parse_args()
    console.configure(verbose=args.verbose)
    try:
        if args.config is None:
            if not args.csv_path or not args.metadata_path:
                parser.error("--csv-path and --metadata-path are required without --config")
            config, _ = dataset_config(args.csv_path, args.metadata_path, args.output_directory)
        else:
            config = load_config(args.config)
            data = config.setdefault("data", {})
            if not isinstance(data, dict):
                parser.error("data in the configuration must be a mapping")
            for key, override in (
                ("csv_path", args.csv_path),
                ("metadata_path", args.metadata_path),
            ):
                if override:
                    data[key] = override
                if not data.get(key):
                    flag = key.replace("_", "-")
                    parser.error(f"Set data.{key} in the configuration or pass --{flag}")
            if args.output_directory:
                config["output"]["directory"] = args.output_directory
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))
    if args.training_seed is not None:
        config["training"]["seed"] = args.training_seed
    if args.device:
        config["device"] = args.device
    run(config)


if __name__ == "__main__":
    main()
