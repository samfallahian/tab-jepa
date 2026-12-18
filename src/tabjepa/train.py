"""Train TabJEPA-Flow from a CSV file and dataset metadata."""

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
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from tabjepa import console
from tabjepa.association import (
    STRUCTURE_THRESHOLD,
    association_matrix,
    mean_absolute_error,
    retention,
    structured_pairs,
)
from tabjepa.checkpoint import load_checkpoint, save_checkpoint, source_sha256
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
from tabjepa.evaluation import sample_fidelity_metrics
from tabjepa.masking import MaskingConfig, MaskSampler
from tabjepa.models.decoders import HeterogeneousDecoder
from tabjepa.models.flow import ResidualFlow
from tabjepa.models.model import TabJEPAFlowModel
from tabjepa.relationships import learn_relationship_matrix
from tabjepa.schema import ValueState
from tabjepa.synthesis import synthesize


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

    The test block is taken from the *front* of the permutation, which is where the
    two-way split used to take its validation rows. At a fixed seed the holdout file
    therefore contains exactly the rows it contained before, and evaluation numbers
    stay comparable across this change; the new validation split is carved out of
    what used to be training data.
    """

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
class AssociationReference:
    """ """

    preprocessor: TabularPreprocessor
    real_matrix: np.ndarray
    pairs: tuple[tuple[int, int], ...]
    rows: int
    flow_steps: int
    refinement_rounds: int
    quality_frame: pd.DataFrame | None = None
    bias_corrected: bool = False
    # Per numeric column: index and the validation split's encoded-axis standard
    # deviation over observed cells. ``sample_std_ratio`` divides the sampled batch's
    # spread by this; it reads 1.0 when the generator neither shrinks nor inflates.
    numeric_columns: tuple[int, ...] = ()
    encoded_std: tuple[float, ...] = ()


@dataclass(frozen=True)
class ValidationSet:
    """A validation loader with the two fixed mask regimes it is scored under.

    ``masks`` follows the training curriculum. ``unconditional_masks`` is all-true,
    which is the regime ``tabjepa-sample`` actually runs in -- every column
    generated from no context at all. The curriculum metric is dominated by easy
    partially-observed rows and can look healthy while unconditional generation is
    poor, so both are reported.

    Masks are fixed because fresh random masks make the number incomparable
    between epochs, which defeats early stopping and best-checkpoint selection.
    ``noise_seed`` does the same job for the flow loss, which draws its own noise
    and time.
    """

    loader: DataLoader
    masks: tuple[torch.Tensor, ...]
    unconditional_masks: tuple[torch.Tensor, ...]
    noise_seed: int
    association: AssociationReference | None = None


def _build_validation_set(
    loader: DataLoader,
    mask_sampler: MaskSampler,
    seed: int,
    association: AssociationReference | None = None,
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
        noise_seed=seed,
        association=association,
    )


def _build_association_reference(
    preprocessor: TabularPreprocessor,
    validation_frame: pd.DataFrame,
    config: dict,
    sampling_rounds: int = 0,
) -> AssociationReference | None:
    """Precompute the real association structure, or ``None`` when disabled.

    ``association_refinement_rounds`` defaults to the sampler's own setting so the
    diagnostic measures the configuration that will actually be shipped.
    """

    rows = int(config.get("association_rows", 0))
    if rows <= 0:
        return None
    bias_corrected = config.get("association_bias_correction", False)
    if not isinstance(bias_corrected, bool):
        # A quoted "false" would otherwise be truthy.
        raise ValueError("association_bias_correction must be true or false")
    sample_rows = config.get("association_sample_rows")
    if sample_rows is None:
        # Legacy: never generate more rows than the validation split holds.
        sample_rows = min(rows, len(validation_frame))
    else:
        sample_rows = int(sample_rows)
        if sample_rows < 2:
            raise ValueError("association_sample_rows must be at least 2")
    real_matrix = association_matrix(
        validation_frame, preprocessor.schema, bias_corrected=bias_corrected
    )
    pairs = structured_pairs(
        real_matrix, float(config.get("association_threshold", STRUCTURE_THRESHOLD))
    )
    quality = config.get("flow_selection", "loss") == "sample_quality"
    if not pairs and not quality:
        return None
    encoded = preprocessor.transform(validation_frame)
    numeric_columns: list[int] = []
    encoded_std: list[float] = []
    reconstructed = HeterogeneousDecoder._reconstructed_columns(preprocessor.schema, preprocessor)
    for index, feature in enumerate(preprocessor.schema.features):
        # These cells are zero placeholders until inverse preprocessing rebuilds
        # them. Counting them manufactured ~0.096 spread on Adult (education-num).
        if not feature.is_numeric or index in reconstructed:
            continue
        observed = encoded.states[:, index] == int(ValueState.OBSERVED)
        if observed.sum() < 2:
            continue
        spread = float(np.std(encoded.values[observed, index]))
        if spread > 0:
            numeric_columns.append(index)
            encoded_std.append(spread)
    return AssociationReference(
        preprocessor=preprocessor,
        real_matrix=real_matrix,
        pairs=pairs,
        rows=sample_rows,
        flow_steps=int(config.get("association_flow_steps", 32)),
        refinement_rounds=int(
            config.get("association_refinement_rounds", sampling_rounds)
        ),
        quality_frame=validation_frame.copy(deep=True) if quality else None,
        bias_corrected=bias_corrected,
        numeric_columns=tuple(numeric_columns),
        encoded_std=tuple(encoded_std),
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


def _build_schedule(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    config: dict,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup into cosine decay, floored at ``min_lr_fraction``.

    Retained as the reference implementation of the pre-September-18 schedule.
    Training goes through :class:`_Schedule`, whose ``cosine`` mode a test pins to
    this function step for step; keeping it is what makes that equivalence a
    check rather than a claim.

    A pre-LN transformer stack started at full learning rate spends its first few
    hundred steps poorly conditioned, and a constant rate never lets the flow
    settle near ``t -> 1`` where sample fidelity is decided.
    """

    warmup = max(1, int(total_steps * float(config.get("warmup_fraction", 0.03))))
    floor = float(config.get("min_lr_fraction", 0.05))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return floor + (1.0 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class _Schedule:
    """Warmup, then either a budget-shaped cosine or a plateau-triggered anneal.

    ``cosine`` is the historical schedule: decay is laid out over the whole epoch
    budget, so the budget *is* the schedule. Two consequences kept showing up in
    the logs. Any early stop lands at a high learning rate -- creditcard's flow was
    once cut at epoch 73 of 240 with the rate at 2.5e-4 of 3e-4 -- and a budget
    generous enough to be safe is spent in full on every dataset, converged or
    not. On run 20260918 the representation stage's best epoch was 58-60 of 60 on
    four datasets and the flow's quality score was still improving at 240 of 240 on
    four, so both budgets were binding, while the only remedy on offer was a
    bigger budget that would cost hours where it was not needed.

    ``plateau_anneal`` separates the two decisions. The rate stays at its peak for
    as long as the stage's *selection* metric keeps improving; when that metric has
    stalled for its patience -- or the budget is close enough that the anneal must
    start now -- the rate follows one cosine down to ``min_lr_fraction`` over
    ``anneal_epochs`` and the stage ends. Every run therefore finishes with a decay
    phase, which is where most of the flow's sample quality has been gained, and no
    run pays for epochs after convergence. Selection continues to pick the best
    epoch it saw, in either phase.
    """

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
        return self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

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
            reason = "plateau" if stalled else (
                "budget" if epoch >= self.max_epochs - self.anneal_epochs else ""
            )
            if reason:
                self.anneal_start = self.step_count
                self.anneal_reason = reason
                console.event(
                    f"{stage}: learning-rate anneal begins at epoch {epoch + 1} "
                    f"({self.anneal_epochs} epochs, reason: {reason})"
                )
                console.record(event="anneal_begins", stage=stage, epoch=epoch + 1,
                               anneal_epochs=self.anneal_epochs, reason=reason)
            return False
        return self.finished


class _BestWeights:
    """Track the best validation score for one stage and hold its weights.

    Weights are snapshotted to CPU so a long run does not accumulate a second
    copy of the model in device memory.
    """

    def __init__(self, model: TabJEPAFlowModel, patience: int):
        self.model = model
        self.patience = patience
        self.best_score = math.inf
        self.best_epoch = 0
        self._state: dict[str, torch.Tensor] | None = None
        self._stale_epochs = 0

    def update(self, score: float, epoch: int) -> bool:
        """Record a score; return ``True`` when the stage should stop early."""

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
    """Selection score for stages that serve generation. Deliberately omits ``jepa``.

    The JEPA loss is a training objective, not a quality metric. Its floor is the
    conditional entropy of the target embeddings given the context, and that floor
    *rises* as representations become more informative -- a perfectly collapsed
    encoder scores zero. Minimizing it therefore selects for collapse.

    The 2026-08-16 run made this concrete. Using ``jepa + decode + ...`` for
    selection, jepa climbed from 0.014 at epoch 5 to 0.385 at epoch 17 while decode
    fell steadily; their sum turned over at epoch 12, early stopping fired at 17 of
    40, and the stage was cut off with ``decode`` three times worse than the run
    before it. Scoring on the unconditional reconstruction terms instead tracks
    what the sampler actually needs and decreases monotonically.

    **Target-decode terms (2026-09-18).** The ``*_uncond`` terms score the decoder on
    the *predictor's* output under an all-mask context, where that output is one
    constant per column: their floor is the binned marginal entropy, reached in a
    dozen epochs, after which they are noise. But the sampler does not decode
    predictor output -- the flow adds the full residual, so it decodes embeddings in
    the *target* space, and the decoder's accuracy there is ``target_decode_*``
    (already computed by the curriculum pass). Across the twelve dataset-runs of
    2026-09-17 that quantity was still falling at the end of the representation
    stage in ten, while the old score sat on a plateau of sd 0.02-0.08 and the
    patience rule cut the stage at epochs 16, 24, 26, 30 -- random, and at 85% of
    peak learning rate. The dataset cut shortest (california_housing, epoch 16, from
    47 the run before) was the one whose detection AUC and utility regressed. The
    target terms carry the same weights as their unconditional counterparts; they
    have the right sign for collapse, since a collapsed target embedding decodes to
    nothing. ``.get`` keeps hand-built metric dicts in tests scoring as before.
    """

    numeric_weight, categorical_weight = _decode_weights(config)
    return (
        numeric_weight * metrics["decode_numeric_uncond"]
        + categorical_weight * metrics["decode_categorical_uncond"]
        + numeric_weight * float(metrics.get("target_decode_numeric", 0.0))
        + categorical_weight * float(metrics.get("target_decode_categorical", 0.0))
        + float(config["lambda_missing"]) * metrics["missing_uncond"]
        + float(config.get("lambda_constraint", 0.0)) * metrics["constraint_uncond"]
        + _association_term(metrics, config)
    )


def _association_term(metrics: dict[str, float], config: dict) -> float:
    """The association error's contribution to a selection score.

    Every other term in these scores is per-cell reconstruction, which is why selection
    was blind to joint structure. This is the term that can see it -- but it is weighted
    ``0.0`` until a run demonstrates that ``assoc_error`` tracks sampled retention.
    Selecting on an unvalidated proxy is precisely how the ``jepa``-in-the-score mistake
    happened: it cut a stage off at epoch 12 of 40 and left ``decode`` three times worse.

    Arm it by setting ``lambda_association`` once the per-epoch curve has been compared
    against ``scripts/association_retention.py`` on a real sample. A weight of 1.0 makes
    it worth roughly 3% of the score at run 7's magnitudes, which is enough to break ties
    without overriding reconstruction.
    """

    weight = float(config.get("lambda_association", 0.0))
    if weight == 0.0 or "assoc_error" not in metrics:
        return 0.0
    return weight * float(metrics["assoc_error"])


def _sample_quality_score(metrics: dict[str, float]) -> float:
    """Equal-weight errors: marginals, detection and strong-pair associations.

    Retention alone rewards neither marginal fidelity nor distinguishability.
    Keep this score separate from latent MSE, whose scale changes during training.
    """
    values = [metrics[key] for key in
              ("sample_marginal_error", "sample_detection_error", "assoc_error")]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("sample-quality selection requires finite fidelity metrics")
    return float(np.mean(values))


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
            title, f"up to {epochs} epoch{'' if epochs == 1 else 's'} {dot} "
                   f"{batches:,} batch{'' if batches == 1 else 'es'}/epoch",
        )
        console.note(legend)
        self.table = console.EpochTable(columns, epochs)

    def progress(self, epoch: int) -> console.Progress:
        # Off a terminal, a line only for epochs slow enough that a log reader would
        # otherwise wonder whether the run is alive.
        return console.Progress(
            self.batches, f"{self.stage} {epoch}/{self.epochs}", unit="batch", plain_every=60.0,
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
            stage=self.stage, epoch=epoch, epochs=self.epochs, seconds=seconds, lr=lr,
            score=score, best_epoch=best.best_epoch, best_score=best.best_score,
            improved=improved, train=training, validation=validation, **(extra or {}),
        )

    def stopped(self, epoch: int, best_epoch: int, schedule: _Schedule, patience: str) -> None:
        if schedule.mode == "plateau_anneal":
            reason = f"anneal finished (started on {schedule.anneal_reason or 'n/a'})"
        else:
            reason = f"no improvement for {patience}"
        console.event(f"stopping early at epoch {epoch}: {reason}")
        console.record(event="early_stop", stage=self.stage, epoch=epoch,
                       best_epoch=best_epoch, schedule=schedule.mode, reason=reason)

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
        console.record(event="stage_finished", stage=self.stage, seconds=elapsed,
                       best_epoch=best.best_epoch, best_score=best.best_score, **summary)


# (title, best_epoch, epochs, best_score, seconds) for the end-of-run summary.
_STAGE_RESULTS: list[tuple[str, int, int, float, float]] = []

def _legend(score: str = "selection score", *extra: str) -> str:
    parts = ["train = mean training loss, every other column is on validation",
             f"score = {score} (lower is better)", *extra]
    return "; ".join(parts)


def train_representation(
    model: TabJEPAFlowModel,
    loader: DataLoader,
    mask_sampler: MaskSampler,
    device: torch.device,
    config: dict,
    validation: ValidationSet,
) -> None:
    epochs = int(config["representation_epochs"])
    if epochs <= 0:
        return
    trained_modules = (
        model.jepa.online_tokenizer,
        model.jepa.online_encoder,
        model.jepa.predictor,
        model.decoder,
    ) + tuple(module for module in (model.predictor_decoder, model.clean_decoder) if module is not None)
    parameters = [
        parameter for module in trained_modules for parameter in module.parameters()
    ]
    optimizer = _optimizer(
        chain.from_iterable(module.named_parameters() for module in trained_modules),
        float(config["learning_rate"]),
        float(config["weight_decay"]),
    )
    total_steps = max(1, epochs * len(loader))
    schedule = _Schedule(
        optimizer, len(loader), epochs, config,
        anneal_epochs=int(config.get("representation_anneal_epochs", 0)),
    )
    patience = int(config.get("early_stopping_patience", 0))
    best = _BestWeights(model, patience)
    report = _StageReport(
        "representation", "Representation", epochs, len(loader),
        (
            console.Column("train"),
            console.Column("jepa", priority=3),
            console.Column("tgt_num"),
            console.Column("tgt_cat"),
            console.Column("unc_num", priority=2),
            console.Column("unc_cat", priority=2),
            console.Column("rank", "f1", width=6, priority=1),
        ),
        _legend("selection score",
                "tgt_*/unc_* = decode NLL from target / unconditional embeddings",
                "rank = target effective rank (collapse check)"),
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
            # No sampled association diagnostic here: the flow is untrained until its own
            # stage, so generated rows would be noise and must not enter selection.
            bar.update(status="validating")
            metrics = validate(model, validation, device)
        score = _generation_score(metrics, config)
        exhausted = best.update(score, epoch)
        training = _average(epoch_metrics)
        training_total = running / max(1, len(epoch_metrics))
        report.epoch(
            epoch, time.monotonic() - started, optimizer,
            {
                "train": training_total,
                "jepa": training.get("jepa"),
                "tgt_num": metrics.get("target_decode_numeric"),
                "tgt_cat": metrics.get("target_decode_categorical"),
                "unc_num": metrics.get("decode_numeric_uncond"),
                "unc_cat": metrics.get("decode_categorical_uncond"),
                "rank": metrics.get("target_rank"),
            },
            score, best, {"total": training_total, **training}, metrics,
        )
        if schedule.control("representation", epoch, exhausted):
            report.stopped(epoch, best.best_epoch, schedule, f"{patience} epochs")
            break
    best.restore()
    report.finish(best)


@torch.no_grad()
def _calibrate_flow_residuals(
    model: TabJEPAFlowModel, loader: DataLoader, device: torch.device,
) -> None:
    """Fit latent units on training rows only, after selecting representation weights.

    The unconditional predictor is constant in eval mode. Centering its residual
    and scaling by target variation makes unit Gaussian noise commensurate with
    the data-bearing directions, rather than the arbitrary encoder coordinates.
    Keep these units fixed throughout flow and joint optimization.
    """
    if not model.flow.normalize_residuals:
        return
    model.eval()
    whiten = model.flow.whiten_residuals
    count = 0
    mean = second = None
    for values, states in loader:
        values, states = values.to(device), states.to(device)
        mask = torch.ones_like(states, dtype=torch.bool)
        _, _, predicted, _, target = model._encode(values, states, mask)
        residual = (target - predicted).cpu().double()
        batch_mean = residual.mean(dim=0)
        centered = residual - batch_mean
        # Whitening needs the full per-column covariance; the diagonal path keeps
        # the per-dimension second moment it always used.
        batch_second = (
            torch.einsum("bcd,bce->cde", centered, centered) if whiten
            else centered.square().sum(dim=0)
        )
        rows = len(values)
        if mean is None:
            mean, second = batch_mean, batch_second
        else:
            delta = batch_mean - mean
            correction = count * rows / (count + rows)
            second += batch_second + (
                torch.einsum("cd,ce->cde", delta, delta) if whiten else delta.square()
            ) * correction
            mean += delta * rows / (count + rows)
        count += rows
    if count < 2:
        raise ValueError("flow normalization requires at least two training rows")
    if whiten:
        model.flow.set_residual_covariance(mean.float(), (second / count))
        scale = model.flow.residual_scale
        # Effective rank of the *residual* covariance per column, from the floored
        # eigen-spectrum: how many principal axes the flow actually has to model.
        spectrum = scale.double().square()
        share = spectrum / spectrum.sum(dim=-1, keepdim=True)
        rank = torch.exp(-(share * share.clamp_min(1e-12).log()).sum(dim=-1))
        console.note(
            f"flow residual calibration on {count:,} rows: principal whitening, eigen-sd "
            f"min {float(scale.min()):.4f} / median {float(scale.median()):.4f} / "
            f"max {float(scale.max()):.4f} (floor {model.flow.scale_floor:.4f}), "
            f"median effective rank {float(rank.median()):.1f}"
        )
        console.record(event="flow_calibration", rows=count, whitening="principal",
                       eigen_sd_min=float(scale.min()), eigen_sd_median=float(scale.median()),
                       eigen_sd_max=float(scale.max()), floor=model.flow.scale_floor,
                       effective_rank_median=float(rank.median()))
        return
    scale = (second / count).clamp_min(0).sqrt()
    model.flow.set_residual_statistics(mean.float(), scale.float())
    console.note(
        f"flow residual calibration on {count:,} rows: scale "
        f"min {float(scale.min()):.4f} / median {float(scale.median()):.4f} / "
        f"max {float(scale.max()):.4f} (floor {model.flow.scale_floor:.4f})"
    )
    console.record(event="flow_calibration", rows=count, scale_min=float(scale.min()),
                   scale_median=float(scale.median()), scale_max=float(scale.max()),
                   floor=model.flow.scale_floor)


@torch.no_grad()
def _update_flow_average(averaged: ResidualFlow, current: ResidualFlow, decay: float) -> None:
    """Average weights only; calibration buffers retain their exact current values."""
    for target, source in zip(averaged.parameters(), current.parameters(), strict=True):
        target.lerp_(source.detach(), 1.0 - decay)
    for target, source in zip(averaged.buffers(), current.buffers(), strict=True):
        target.copy_(source)


def _validate_flow_options(config: dict) -> None:
    retired = sorted(key for key in config
                     if key.startswith('flow_sample_') or key == 'flow_save_final_candidates')
    if retired:
        raise ValueError('Retired experimental flow options: ' + ', '.join(retired)
                         + '. Use the final dataset configs; see CONFIG_INSTRUCTION.md.')
    keep = str(config.get("flow_checkpoint", "best"))
    if keep not in _FLOW_CHECKPOINTS:
        raise ValueError("flow_checkpoint must be 'best', 'final' or 'both'")
    if keep != "best":
        # Both exclusions keep "final" meaning one thing: the weights the flow stage
        # ended with. Joint fine-tuning moves the flow again afterwards, and a warm
        # start exists precisely to keep the incoming weights unless an epoch beats them.
        if int(config.get("joint_epochs", 0)) > 0:
            raise ValueError(f"flow_checkpoint: {keep} requires joint_epochs: 0")
        if str(config.get("flow_initialization", "fresh")) == "checkpoint":
            raise ValueError(
                f"flow_checkpoint: {keep} cannot be combined with flow_initialization: checkpoint"
            )


_FLOW_CHECKPOINTS = ("best", "final", "both")


def final_checkpoint_path(checkpoint: Path) -> Path:
    """Where ``flow_checkpoint: both`` writes the end-of-stage flow: ``<name>-final<ext>``."""

    return checkpoint.with_name(f"{checkpoint.stem}-final{checkpoint.suffix}")


def _resolve_training_config(config: dict, validation_rows: int) -> dict:
    if config.get("flow_selection") != "auto":
        return config
    # Heart Disease's 45-row validation split gave noisy sample-quality metrics.
    if validation_rows >= 100 and int(config.get("association_rows", 0)) >= 2:
        resolved = {**config, "flow_selection": "sample_quality"}
    else:
        resolved = {**config, "flow_selection": "loss", "association_rows": 0}
    console.note(
        f"flow selection: {resolved['flow_selection']} "
        f"(auto, from {validation_rows:,} validation rows)"
    )
    return resolved


def train_flow(
    model: TabJEPAFlowModel,
    loader: DataLoader,
    mask_sampler: MaskSampler,
    device: torch.device,
    config: dict,
    validation: ValidationSet,
    *, preserve_flow: bool = False,
) -> dict[str, torch.Tensor] | None:
    """Train the flow on the frozen representation and install the selected weights.

    Returns the end-of-stage flow weights under ``flow_checkpoint: both`` so the caller
    can write them beside the selected checkpoint, and ``None`` otherwise.
    """

    _validate_flow_options(config)
    epochs = int(config["flow_epochs"])
    if epochs <= 0:
        return None
    # ``flow_checkpoint`` chooses which weights the stage hands back. ``best`` is the
    # selected evaluation, as always. ``final`` is the flow the stage ended with -- the
    # averaged weights when averaging is on -- and ``both`` keeps ``best`` installed and
    # returns the final weights for a second checkpoint file. It was added to measure a
    # selection effect: on the twelve flow stages of 20261211-140740 .. 20261212-154708
    # the detection term of the averaged flow's score scattered by 0.004-0.013 about its
    # trend (standard deviation over the last 160 peak-rate epochs) while the marginal
    # term scattered by 0.001-0.002, and the four stages that did not select one of
    # their last three evaluations each selected one whose detection term was below
    # both neighbouring evaluations (0.0009 against 0.016 on California Housing
    # ``flow8``, which saved epoch 240 of 310). See MODEL_REVIEW.md.
    # The measurement (runs 20261212-flowonly6, -flowonly8, -flow700; both snapshots of
    # six stages scored on the holdout): the final weights were higher on the 20-draw
    # overall score in all six, and on retention moved -0.5 to +3.5 points, beyond the
    # sampling band on Online Shoppers and Bank. The five benchmark configs therefore set
    # ``final``; the code default stays ``best``. See MODEL_REVIEW.md.
    # Anneal trigger, scores and logs are unaffected by the choice.
    keep = str(config.get("flow_checkpoint", "best"))
    if keep != "best" and preserve_flow:
        raise ValueError(f"flow_checkpoint: {keep} cannot continue a checkpoint's flow")
    selection = str(config.get("flow_selection", "loss"))
    if selection not in {"loss", "sample_quality"}:
        raise ValueError("flow_selection must be 'loss' or 'sample_quality'")
    interval = int(config.get("flow_quality_interval", 10))
    if interval <= 0:
        raise ValueError("flow_quality_interval must be positive")
    quality = selection == "sample_quality"
    if quality and (validation.association is None
                    or validation.association.quality_frame is None
                    or validation.association.rows < 2):
        raise ValueError("sample_quality requires association_rows >= 2 and a validation reference")
    decay = float(config.get("flow_ema_decay", 0.0))
    if not math.isfinite(decay) or not 0 <= decay < 1:
        raise ValueError("flow_ema_decay must be finite and in [0, 1)")
    candidates = str(config.get("flow_selection_candidates", "both"))
    if candidates not in {"both", "ema"}:
        raise ValueError("flow_selection_candidates must be 'both' or 'ema'")
    averaged_only = candidates == "ema"
    if averaged_only and not decay:
        raise ValueError("flow_selection_candidates: ema requires flow_ema_decay > 0")
    # Weight averaging is available under both selection rules. Under sample quality
    # the two variants are compared on the sampled quality score; under loss selection
    # they are compared on the same validation loss the stage already selects on, which
    # needs no sampling. Heart Disease is the case that motivated this: it is the one
    # dataset whose 45-row validation split makes a sampled quality score noise, so it
    # selects on loss -- and it was therefore the only dataset denied weight averaging,
    # despite being the one that needs it most (212 training rows at batch 32 is seven
    # optimizer steps per epoch, so its gradients are by far the noisiest in the suite).
    # Under sample-quality selection the *loss* criterion must not end the stage.
    # It used to: ``early_stopping_patience`` counted stale loss epochs regardless of
    # ``flow_selection``, so on run 20260917 the creditcard flow stopped at epoch
    # 73 of 240 with the cosine schedule still at 2.5e-4 (peak is 3e-4) -- the
    # validation loss had merely reached its high-LR noise floor. Adult, which ran
    # its budget, took its quality score from 0.075 at epoch 60 to 0.038 at epoch
    # 210, almost entirely during LR decay. Stopping early under a cosine schedule
    # sized for the full budget always stops at a high learning rate, which is the
    # worst place to stop a flow. Quality selection therefore gets its own patience,
    # counted in quality *evaluations*, and ``0`` (the default) runs the budget.
    quality_patience = int(config.get("flow_quality_patience", 0))
    if quality_patience < 0:
        raise ValueError("flow_quality_patience must be nonnegative")
    loss_patience = int(config.get("early_stopping_patience", 0))
    columns = [
        console.Column("train"),
        console.Column("flow"),
        console.Column("flow_unc"),
        console.Column("assoc", "pct", width=7),
    ]
    if quality:
        columns.append(console.Column("loss", priority=2))
    if decay:
        columns.append(console.Column("ema", priority=1))
    every = "every epoch" if interval == 1 else f"every {interval} epochs"
    criterion = f"sampled-batch quality, {every}" if quality else "flow + flow_unc"
    report = _StageReport(
        "flow", "Flow", epochs, len(loader), tuple(columns),
        _legend(criterion, "assoc = association retention of a sampled batch",
                *(["loss = flow + flow_unc"] if quality else []),
                *(["ema = score of the weight-averaged flow"] if decay else []),
                *(["only the weight-averaged flow is a selection candidate"]
                  if averaged_only else [])),
    )
    if not preserve_flow:
        _calibrate_flow_residuals(model, loader, device)
    averaged = deepcopy(model.flow).eval().requires_grad_(False) if decay else None
    best_variant = "raw"
    stale_quality_evaluations = 0
    loss_plateau_reported = False
    model.jepa.eval()
    model.decoder.eval()
    # ``_oracle_metrics`` decodes real EMA target latents with the generation decoder.
    # Both are frozen for this entire stage -- the optimizer below holds only flow
    # parameters, ``update_target`` is not called here, and the two modules are in
    # eval mode -- and the diagnostic re-seeds its generator identically per call, so
    # the result cannot change between epochs. It was nonetheless recomputed every
    # epoch, decoding ``association_rows`` rows through the decoder and building an
    # association matrix: 240 times per dataset on run 20260917, which produced
    # exactly one distinct value per dataset in the logs (adult
    # ``oracle_assoc_error=0.0231`` throughout, against 21 distinct values in the
    # representation stage, where these modules do train). Computed once here, the
    # reported numbers are identical and the work is gone.
    frozen_oracle = _oracle_metrics(model, validation, device)
    if frozen_oracle:
        console.note(
            "oracle (decoder on real target latents): association retention "
            f"{console.number(frozen_oracle.get('oracle_assoc_retention'), 'pct')}, "
            f"std ratio {console.number(frozen_oracle.get('oracle_std_ratio'))} "
            "-- the ceiling the flow is chasing"
        )
    parameters = list(model.flow.parameters())
    optimizer = _optimizer(
        model.flow.named_parameters(),
        float(config["learning_rate"]),
        float(config["weight_decay"]),
    )
    schedule = _Schedule(
        optimizer, len(loader), epochs, config,
        anneal_epochs=int(config.get("flow_anneal_epochs", 0)),
    )
    best = _BestWeights(model, loss_patience)
    sample_best = _BestWeights(model, 0) if quality else None
    if preserve_flow:
        # A short continuation must earn its place against the incoming weights.
        # Preserve calibration too: changing it would change the starting sampler.
        initial = validate(model, validation, device, sample_associations=quality,
                           oracle=frozen_oracle)
        initial_loss = initial["flow"] + initial["flow_uncond"]
        if not quality:
            initial_loss += _association_term(initial, config)
        best.update(initial_loss, 0)
        initial_score = initial_loss
        if sample_best is not None:
            initial_score = _sample_quality_score(initial)
            sample_best.update(initial_score, 0)
        report.epoch(
            0, None, None,
            {"flow": initial.get("flow"), "flow_unc": initial.get("flow_uncond"),
             "assoc": initial.get("assoc_retention"), "loss": initial_loss},
            initial_score, sample_best if sample_best is not None else best, {}, initial,
            marker="start",
        )
    for epoch in range(1, epochs + 1):
        # ``validate`` puts the whole model in eval mode; only the flow returns to
        # training mode, so the backbone stays deterministic across every epoch.
        model.flow.train()
        losses: list[float] = []
        started = time.monotonic()
        sample_now = validation.association is not None and (
            not quality or epoch == 1 or epoch % interval == 0 or epoch == epochs
        )
        averaged_metrics: dict[str, float] = {}
        averaged_score: float | None = None
        sample_score: float | None = None
        with report.progress(epoch) as bar:
            for values, states in loader:
                values, states = values.to(device), states.to(device)
                target_mask = mask_sampler.sample(values)
                loss = model.flow_loss(values, states, target_mask, backbone_grad=False)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, float(config["gradient_clip_norm"]))
                optimizer.step()
                if averaged is not None:
                    _update_flow_average(averaged, model.flow, decay)
                schedule.step()
                losses.append(float(loss.detach().cpu()))
                bar.advance(loss=float(np.mean(losses)))
            bar.update(status="validating + sampling" if sample_now else "validating")
            metrics = validate(
                model, validation, device, sample_associations=sample_now, oracle=frozen_oracle,
            )
            # Weight both regimes equally: the flow serves conditional imputation and
            # unconditional synthesis, and the curriculum metric alone is dominated by
            # easy partially-observed rows. The association term is the flow's own product
            # and is weighted zero until it has been validated -- see ``_association_term``.
            score = metrics["flow"] + metrics["flow_uncond"]
            loss_score = score
            if not quality:
                score += _association_term(metrics, config)
            if averaged is not None and not quality:
                # Score the averaged weights on the same objective, then record whichever
                # variant won -- with that variant installed, so the snapshot holds it.
                # ``best.update`` is still called exactly once per epoch, leaving the
                # patience count (and therefore the anneal trigger) unchanged.
                raw_flow = model.flow
                try:
                    model.flow = averaged
                    averaged_metrics = validate(
                        model, validation, device, sample_associations=False,
                        oracle=frozen_oracle,
                    )
                    averaged_score = (
                        averaged_metrics["flow"] + averaged_metrics["flow_uncond"]
                        + _association_term(averaged_metrics, config)
                    )
                    if averaged_only or averaged_score < score:
                        exhausted = best.update(averaged_score, epoch)
                        if best.best_epoch == epoch:
                            best_variant = "ema"
                        score = averaged_score
                    else:
                        model.flow = raw_flow
                        exhausted = best.update(score, epoch)
                        if best.best_epoch == epoch:
                            best_variant = "raw"
                finally:
                    model.flow = raw_flow
            else:
                exhausted = best.update(score, epoch)
            if sample_best is not None:
                if exhausted and not loss_plateau_reported:
                    # Informational only: the stage is selected and, if at all, stopped
                    # on sample quality. See ``flow_quality_patience`` above.
                    console.event(
                        f"flow: validation loss plateaued at epoch {epoch} (best "
                        f"{best.best_epoch}); not stopping, selection is {selection}"
                    )
                    loss_plateau_reported = True
                exhausted = False
                if sample_now:
                    previous_best = sample_best.best_score
                    sample_score = _sample_quality_score(metrics)
                    if not averaged_only:
                        if sample_score < sample_best.best_score:
                            best_variant = "raw"
                        sample_best.update(sample_score, epoch)
                    if averaged is not None:
                        raw = model.flow
                        try:
                            model.flow = averaged
                            averaged_metrics = _association_metrics(
                                model, validation.association, device, validation.noise_seed,
                            )
                            averaged_score = _sample_quality_score(averaged_metrics)
                            if averaged_score < sample_best.best_score:
                                best_variant = "ema"
                            sample_best.update(averaged_score, epoch)
                        finally:
                            model.flow = raw
                    # One evaluation compares both variants; it is stale only if neither
                    # improved on the best score seen so far.
                    if sample_best.best_score < previous_best:
                        stale_quality_evaluations = 0
                    else:
                        stale_quality_evaluations += 1
                    if quality_patience and stale_quality_evaluations >= quality_patience:
                        exhausted = True

        selected = sample_best if sample_best is not None else best
        improved = selected.best_epoch == epoch
        report.epoch(
            epoch, time.monotonic() - started, optimizer,
            {
                "train": float(np.mean(losses)) if losses else None,
                "flow": metrics.get("flow"),
                "flow_unc": metrics.get("flow_uncond"),
                "assoc": metrics.get("assoc_retention"),
                "loss": loss_score,
                "ema": averaged_score,
            },
            sample_score if quality else score, selected,
            {"flow": float(np.mean(losses)) if losses else float("nan")}, metrics,
            marker="ema" if improved and best_variant == "ema" else "",
            extra={"ema": averaged_metrics} if averaged_metrics else None,
            improved=improved,
        )
        # Under quality selection ``exhausted`` is the quality patience; under loss
        # selection it is the loss patience. Either stops the stage outright on the
        # cosine schedule and starts the anneal on the plateau schedule.
        if schedule.control("flow", epoch, exhausted):
            report.stopped(
                epoch, selected.best_epoch, schedule,
                f"{quality_patience} quality evaluations" if quality else f"{loss_patience} epochs",
            )
            break
    selected = sample_best if sample_best is not None else best
    final_state: dict[str, torch.Tensor] | None = None
    if keep != "best":
        # Taken before ``restore``: under loss selection with averaging the winning
        # module may be the one installed, and restoring loads into whatever is.
        ending = averaged if averaged is not None else model.flow
        final_state = {
            name: tensor.detach().cpu().clone() for name, tensor in ending.state_dict().items()
        }
    selected.restore()
    if keep == "final":
        assert final_state is not None
        model.flow.load_state_dict(final_state)
    summary: dict[str, object] = {"selection": selection, "variant": best_variant}
    if sample_best is not None:
        summary["loss-best epoch"] = best.best_epoch
    if keep != "best":
        summary["checkpoint"] = keep
        summary["final epoch"] = epoch
        summary["final variant"] = "ema" if averaged is not None else "raw"
    report.finish(selected, **summary)
    return final_state if keep == "both" else None


def _save_final_flow(
    model: TabJEPAFlowModel, final_state: dict[str, torch.Tensor], save,
) -> None:
    """Call ``save`` with the end-of-stage flow installed, then put the selection back.

    The second checkpoint must differ from the first in the flow weights only, so the
    model object is shared and the selected weights are reinstated whatever happens.
    """

    selected = {
        name: tensor.detach().cpu().clone() for name, tensor in model.flow.state_dict().items()
    }
    model.flow.load_state_dict(final_state)
    try:
        save()
    finally:
        model.flow.load_state_dict(selected)


def train_joint(
    model: TabJEPAFlowModel,
    loader: DataLoader,
    mask_sampler: MaskSampler,
    device: torch.device,
    config: dict,
    validation: ValidationSet,
) -> None:
    epochs = int(config.get("joint_epochs", 0))
    if epochs <= 0:
        return
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = _optimizer(
        model.named_parameters(),
        float(config["joint_learning_rate"]),
        float(config["weight_decay"]),
    )
    schedule = _Schedule(
        optimizer, len(loader), epochs, config,
        anneal_epochs=int(config.get("joint_anneal_epochs", 0)),
    )
    patience = int(config.get("early_stopping_patience", 0))
    best = _BestWeights(model, patience)
    report = _StageReport(
        "joint", "Joint fine-tuning", epochs, len(loader),
        (
            console.Column("train"),
            console.Column("flow"),
            console.Column("flow_unc"),
            console.Column("tgt_num", priority=2),
            console.Column("tgt_cat", priority=2),
            console.Column("assoc", "pct", width=7, priority=1),
        ),
        _legend("selection score", "epoch 0 is the incoming checkpoint, kept if no epoch beats it"),
    )
    # Joint tuning is optional: retain the incoming flow checkpoint when every
    # fine-tuning epoch makes the same validation objective worse.
    initial_metrics = validate(model, validation, device, sample_associations=True)
    initial_score = _joint_score(initial_metrics, config)
    best.update(initial_score, 0)
    report.epoch(0, None, None, _joint_cells(None, initial_metrics), initial_score, best,
                 {}, initial_metrics, marker="start")
    for epoch in range(1, epochs + 1):
        model.train()
        # The flow was fitted against a *deterministic* backbone: ``train_flow``
        # puts jepa and the decoder in eval mode, so ``predicted``, ``queries`` and
        # ``memory`` carry no dropout noise. Calling ``model.train()`` alone here
        # re-enables dropout on the online encoder and predictor, which shifts the
        # flow's conditioning distribution underneath it. That degraded
        # ``flow_uncond`` in three consecutive runs and never recovered
        # (0.3143 -> 0.3376, 0.1817 -> 0.2202, 0.2443 -> 0.2763). Matching the
        # flow stage's convention keeps one distribution across both stages; the
        # backbone still receives gradient, it just stops being stochastic.
        model.jepa.eval()
        model.decoder.eval()
        metrics: list[dict[str, float]] = []
        running = 0.0
        started = time.monotonic()
        with report.progress(epoch) as bar:
            for values, states in loader:
                values, states = values.to(device), states.to(device)
                target_mask = mask_sampler.sample(values)
                representation, flow = model.joint_losses(values, states, target_mask)
                total = (
                    _weighted_representation_loss(representation, config)
                    + float(config["lambda_flow"]) * flow
                )
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(parameters, float(config["gradient_clip_norm"]))
                optimizer.step()
                schedule.step()
                model.jepa.update_target(float(config["ema_end"]))
                metrics.append(
                    {
                        **{name: float(value.detach().cpu())
                           for name, value in representation.items()},
                        "flow": float(flow.detach().cpu()),
                    }
                )
                running += float(total.detach().cpu())
                bar.advance(loss=running / len(metrics))
            bar.update(status="validating + sampling")
            validation_metrics = validate(model, validation, device, sample_associations=True)
        score = _joint_score(validation_metrics, config)
        exhausted = best.update(score, epoch)
        training_total = running / max(1, len(metrics))
        report.epoch(
            epoch, time.monotonic() - started, optimizer,
            _joint_cells(training_total, validation_metrics), score, best,
            {"total": training_total, **_average(metrics)}, validation_metrics,
        )
        if schedule.control("joint", epoch, exhausted):
            report.stopped(epoch, best.best_epoch, schedule, f"{patience} epochs")
            break
    best.restore()
    report.finish(best, **({"kept": "incoming checkpoint"} if best.best_epoch == 0 else {}))


def _joint_cells(training_total: float | None, metrics: dict[str, float]) -> dict[str, object]:
    return {
        "train": training_total,
        "flow": metrics.get("flow"),
        "flow_unc": metrics.get("flow_uncond"),
        "tgt_num": metrics.get("target_decode_numeric"),
        "tgt_cat": metrics.get("target_decode_categorical"),
        "assoc": metrics.get("assoc_retention"),
    }


def _joint_score(metrics: dict[str, float], config: dict) -> float:
    return _generation_score(metrics, config) + float(config["lambda_flow"]) * (
        metrics["flow"] + metrics["flow_uncond"]
    )


@torch.no_grad()
def _score_masks(
    model: TabJEPAFlowModel,
    validation: ValidationSet,
    masks: tuple[torch.Tensor, ...],
    device: torch.device,
    diagnostics: bool = False,
) -> dict[str, float]:
    generator = torch.Generator()
    generator.manual_seed(validation.noise_seed)
    metrics: list[dict[str, float]] = []
    for (values, states), mask in zip(validation.loader, masks, strict=True):
        values, states = values.to(device), states.to(device)
        target_mask = mask.to(device)
        # One shared forward pass for both families (item 12). Validation runs this
        # twice per epoch -- once per mask regime -- so it was the second-largest
        # consumer of the duplicated encode.
        representation, flow = model.joint_losses(
            values, states, target_mask, generator=generator, diagnostics=diagnostics
        )
        metrics.append(
            {
                **{name: float(value.detach().cpu()) for name, value in representation.items()},
                "flow": float(flow.detach().cpu()),
            }
        )
    return _average(metrics)


@torch.no_grad()
def _association_metrics(
    model: TabJEPAFlowModel,
    reference: AssociationReference,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    """Sample a small batch the way the sampler does, and score its joint structure.

    Every other validation number is per-cell: it can be computed from a forward pass
    over real rows. Association fidelity cannot, because the mechanism that destroys it
    is the *draw* -- the decoder samples each column independently given its embedding,
    so independent per-column noise dilutes correlations. Measuring it means generating
    rows, which is why this is the one diagnostic here that costs a flow integration.

    The generator is seeded identically every epoch, so consecutive epochs share their
    random numbers and the difference between them reflects the model rather than the
    draw -- the same reason the validation masks are fixed. Derived columns are rebuilt
    exactly as ``synthesize`` rebuilds them, so the frame scored here matches what the
    CLI would emit. The constraint repair pass is *not* run: on Adult it touches a
    handful of rows in twenty thousand, and leaving it out keeps this measuring the
    model rather than the repair.
    """

    generator = torch.Generator().manual_seed(seed)
    model.flow.sample_dispersion_log.clear()
    values, states = model.sample_unconditional(
        reference.rows,
        device,
        reference.flow_steps,
        generator=generator,
        refinement_rounds=reference.refinement_rounds,
    )
    schema = reference.preprocessor.schema
    encoded = EncodedTable(
        values.cpu().numpy().astype(np.float32),
        states.cpu().numpy().astype(np.int64),
        tuple(schema.column_names),
    )
    frame = reference.preprocessor.inverse_transform(encoded)
    frame, _ = reference.preprocessor.reconstruct_derived(frame)
    candidate = association_matrix(frame, schema, bias_corrected=reference.bias_corrected)
    metrics = {
        "assoc_error": mean_absolute_error(reference.real_matrix, candidate, reference.pairs),
        "assoc_retention": retention(reference.real_matrix, candidate, reference.pairs),
    }
    if reference.numeric_columns:
        # Dispersion on the *encoded* axis, where the real marginal is uniform, so this
        # is independent of the inverse transform and of tail shape. Run 20260918 read
        # raw-space std ratios of 0.6-0.95 on every dataset once the edge pile was gone;
        # this number, measured every quality evaluation, says whether the generator is
        # shrinking (below 1) or inflating (above 1) before any of that reaches a
        # report. Geometric mean over columns, so 0.5x and 2x do not cancel.
        ratios = []
        for column, real_std in zip(reference.numeric_columns, reference.encoded_std):
            observed = encoded.states[:, column] == int(ValueState.OBSERVED)
            if observed.sum() >= 2:
                ratios.append(float(np.std(encoded.values[observed, column])) / real_std)
        if ratios:
            metrics["sample_std_ratio"] = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-6)))))
    # The first pass of ``sample_unconditional`` is the only all-active one, so the
    # first entry is the unconditional flow's own dispersion; refinement passes are
    # partially conditioned and are not recorded. Its 1.0 reference holds for
    # per-dimension scaling, where every normalized dimension has unit variance by
    # construction; under whitening with a floor most axes are far below unit variance
    # and the number is not interpretable against 1.0.
    if model.flow.sample_dispersion_log:
        metrics["flow_residual_std"] = model.flow.sample_dispersion_log[0]
    if reference.quality_frame is not None:
        metrics.update(sample_fidelity_metrics(reference.quality_frame, frame, schema, seed=seed))
    return metrics


@torch.no_grad()
def _oracle_metrics(
    model: TabJEPAFlowModel, validation: ValidationSet, device: torch.device,
) -> dict[str, float]:
    """Decode true EMA latents to distinguish reconstruction loss from flow error."""
    reference = validation.association
    if reference is None:
        return {}
    generator = torch.Generator().manual_seed(validation.noise_seed)
    sampled_values, sampled_states = [], []
    remaining = reference.rows
    for values, states in validation.loader:
        values, states = values[:remaining].to(device), states[:remaining].to(device)
        target = model.jepa.encode_target(values, states)
        drawn_values, drawn_states = model.decoder.sample(target, generator=generator)
        sampled_values.append(drawn_values.cpu().numpy())
        sampled_states.append(drawn_states.cpu().numpy())
        remaining -= len(values)
        if remaining <= 0:
            break
    encoded = EncodedTable(
        np.concatenate(sampled_values), np.concatenate(sampled_states),
        tuple(reference.preprocessor.schema.column_names),
    )
    frame = reference.preprocessor.inverse_transform(encoded)
    frame, _ = reference.preprocessor.reconstruct_derived(frame)
    candidate = association_matrix(
        frame, reference.preprocessor.schema, bias_corrected=reference.bias_corrected
    )
    metrics = {
        "oracle_assoc_error": mean_absolute_error(reference.real_matrix, candidate, reference.pairs),
        "oracle_assoc_retention": retention(reference.real_matrix, candidate, reference.pairs),
    }
    # Dispersion of the decoder's draw from *real* target embeddings. Near 1.0 here
    # with ``sample_std_ratio`` below it puts the shrinkage in the flow; below 1.0 here
    # puts it in the decoder or the target encoder.
    ratios = []
    for column, real_std in zip(reference.numeric_columns, reference.encoded_std):
        observed = encoded.states[:, column] == int(ValueState.OBSERVED)
        if observed.sum() >= 2:
            ratios.append(float(np.std(encoded.values[observed, column])) / real_std)
    if ratios:
        metrics["oracle_std_ratio"] = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-6)))))
    return metrics


@torch.no_grad()
def validate(
    model: TabJEPAFlowModel,
    validation: ValidationSet,
    device: torch.device,
    sample_associations: bool = False,
    oracle: dict[str, float] | None = None,
) -> dict[str, float]:
    """Score the curriculum regime, plus the unconditional regime for generation.

    ``target_std`` and ``target_rank`` are collapse diagnostics on the EMA target
    branch and are reported for the curriculum regime only: the target encoder
    always sees the full row, so the two regimes differ only in which positions are
    selected and a second copy of the statistic would say the same thing.

    ``sample_associations`` adds ``assoc_error`` and ``assoc_retention``. It is off
    during the representation stage, where the flow is still untrained and a sampled
    batch would be noise, and on for the stages whose output the numbers describe.

    ``oracle`` supplies the oracle reconstruction metrics instead of computing them.
    Pass it when the modules they depend on are frozen -- see ``train_flow``.
    """

    model.eval()
    metrics = _score_masks(model, validation, validation.masks, device, diagnostics=True)
    unconditional = _score_masks(model, validation, validation.unconditional_masks, device)
    for name in (
        "decode_numeric",
        "decode_categorical",
        "missing",
        "constraint",
        "flow",
    ):
        metrics[f"{name}_uncond"] = unconditional[name]
    metrics.update(
        _oracle_metrics(model, validation, device) if oracle is None else oracle
    )
    if sample_associations and validation.association is not None:
        metrics.update(
            _association_metrics(
                model, validation.association, device, validation.noise_seed
            )
        )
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


def _checkpoint_field(path: Path, training_config: dict) -> str:
    """The closing block's checkpoint line.

    Under ``flow_checkpoint: final`` the stage line above it still reports the
    best-scoring epoch, which need not be the epoch the file holds; say so beside the path.
    """

    text = console.paint(str(path), "bold")
    if str(training_config.get("flow_checkpoint", "best")) == "final":
        text += "  (end-of-stage flow weights, whichever epoch the flow line above names)"
    return text


def _run_summary(rows: list[tuple[str, object]]) -> None:
    """The closing block: what each stage selected, then where the artifacts are."""

    dot = console.glyph("dot")
    stages = [
        (title.lower(),
         (f"best epoch {best_epoch}/{epochs} {dot} score "
         f"{console.number(score) if math.isfinite(score) else 'n/a'} {dot} "
         f"{console.duration(seconds)}"))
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
    _validate_flow_options(config["training"])
    if config["training"].get("flow_initialization", "fresh") != "fresh":
        raise ValueError("flow_initialization: checkpoint requires --flow-from-checkpoint "
                         "or flow_source_checkpoint")
    dot = console.glyph("dot")
    seed = int(config.get("seed", 17))
    training_seed = int(config["training"].get("seed", seed))
    seed_everything(training_seed)
    device = resolve_device(config.get("device", "auto"))
    precision = configure_matmul_precision(config.get("float32_matmul_precision"))
    deterministic = configure_determinism(bool(config.get("deterministic", False)))

    data_config = config["data"]
    csv_path = project_path(data_config["csv_path"], config)
    console.header("TabJEPA-Flow training", csv_path.name)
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
    mask_sampler = MaskSampler(schema, MaskingConfig(**config["masking"]), preprocessor)
    relationship_tensor = torch.from_numpy(relationship_matrix)
    model = TabJEPAFlowModel(schema, preprocessor, relationship_tensor, config["model"]).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    output_config = config["output"]
    output_directory = project_path(output_config["directory"], config)
    output_directory.mkdir(parents=True, exist_ok=True)
    # Written before training so the holdout survives an interrupted run. Evaluate
    # against this file, never against the source CSV: the model has seen the rest.
    # These are the *test* rows -- no epoch was selected on them, no weight restored
    # because of them. The validation split, which model selection did steer toward,
    # is deliberately not written here.
    holdout_path = output_directory / "holdout.csv"
    test_frame.to_csv(holdout_path, index=False)
    metrics_path = console.open_metrics_log(output_directory / "metrics.jsonl")

    training_config = _resolve_training_config(config["training"], len(validation_frame))
    sampling_rounds = int(config["sampling"].get("refinement_rounds", 0))
    association = _build_association_reference(
        preprocessor, validation_frame, training_config, sampling_rounds
    )
    association_text = None
    if association is not None:
        association_text = (
            f"{association.rows:,} sampled rows {dot} {association.flow_steps} flow steps "
            f"{dot} {association.refinement_rounds} refinement round"
            f"{'' if association.refinement_rounds == 1 else 's'} (sampler uses "
            f"{sampling_rounds}) {dot} {len(association.pairs)} structured pairs {dot} "
            f"selection weight {float(training_config.get('lambda_association', 0.0))}"
        )
    stage_epochs = {
        name: int(training_config.get(key, 0))
        for name, key in (("representation", "representation_epochs"),
                          ("flow", "flow_epochs"), ("joint", "joint_epochs"))
    }
    console.fields([
        ("dataset", f"{schema.name} {dot} {len(schema.features)} columns"),
        ("rows", (f"{len(train_frame):,} train {dot} {len(validation_frame):,} validation "
                 f"{dot} {len(test_frame):,} test (holdout)")),
        ("device", _device_summary(device, precision, deterministic)),
        ("model", f"{parameter_count:,} parameters"),
        ("stages", f" {dot} ".join(f"{name} {count}" for name, count in stage_epochs.items())
                   + " epochs (max)"),
        ("flow selection", training_config.get("flow_selection", "loss")),
        ("seeds", f"split {seed} {dot} training {training_seed}"),
        ("derived", ", ".join(f"{column} {console.glyph('arrow')} {source}"
                              for column, source in derived.items()) if derived else None),
        ("assoc. check", association_text),
        ("output", output_directory),
        ("metrics log", metrics_path),
    ])
    if rejected:
        # The metadata claims a functional dependency the training data does not
        # support. Rebuilding the column would destroy information, so it is left to
        # the model -- but the disagreement is worth knowing about.
        formatted = ", ".join(f"{name} ({rate:.1%} agreement)" for name, rate in rejected.items())
        console.warning(f"derived_from is not deterministic in the training data, so these "
                        f"columns are modelled instead of rebuilt: {formatted}")
    console.record(
        event="run_started", dataset=schema.name, columns=len(schema.features),
        train_rows=len(train_frame), validation_rows=len(validation_frame),
        test_rows=len(test_frame), device=str(device), parameters=parameter_count,
        seed=seed, training_seed=training_seed, output=str(output_directory),
        derived=derived or {}, rejected_derived=rejected or {},
    )
    validation = _build_validation_set(validation_loader, mask_sampler, seed, association)
    train_representation(model, train_loader, mask_sampler, device, training_config, validation)
    final_flow = train_flow(
        model, train_loader, mask_sampler, device, training_config, validation
    )
    train_joint(model, train_loader, mask_sampler, device, training_config, validation)
    kept_final = str(training_config.get("flow_checkpoint", "best")) == "final"
    console.header("Final validation",
                   "final flow weights" if kept_final else "restored best weights")
    with console.Progress(1, "final validation", unit="pass", plain_every=None) as bar:
        bar.update(status="validating + sampling")
        final_metrics = validate(model, validation, device, sample_associations=True)
    _report_final_validation(final_metrics)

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
    }
    save_checkpoint(checkpoint_path, model, preprocessor, relationship_matrix, config, split=split)
    final_path = None
    if final_flow is not None:
        final_path = final_checkpoint_path(checkpoint_path)
        _save_final_flow(model, final_flow, lambda: save_checkpoint(
            final_path, model, preprocessor, relationship_matrix, config, split=split))

    model.eval()
    sample_frame, report = synthesize(
        model,
        preprocessor,
        rows=8,
        flow_steps=int(config["sampling"]["flow_steps"]),
        device=device,
        generator=torch.Generator().manual_seed(seed),
    )
    preview_path = output_directory / "preview.csv"
    sample_frame.to_csv(preview_path, index=False)
    repairs = {name: count for name, count in report.repairs.items() if count}
    elapsed = time.monotonic() - started
    console.header("Training complete", console.duration(elapsed))
    _run_summary([
        ("checkpoint", _checkpoint_field(checkpoint_path, training_config)),
        ("final flow", f"{final_path}  (same model, end-of-stage flow weights)"
                       if final_path else None),
        ("holdout", f"{holdout_path}  ({len(test_frame):,} test rows; evaluate against this)"),
        ("preview", (f"{preview_path}  (8 rows {dot} repairs {console.mapping(repairs)} "
                    f"{dot} rejection attempts {report.rejection_attempts})")),
        ("metrics log", metrics_path),
    ])
    console.record(event="run_finished", seconds=elapsed, checkpoint=str(checkpoint_path),
                   preview=str(preview_path), repairs=repairs,
                   rejection_attempts=report.rejection_attempts,
                   **({"final_checkpoint": str(final_path)} if final_path else {}))
    return checkpoint_path


# The headline numbers of the final validation pass, in display order, with format.
_FINAL_HEADLINES = (
    ("flow", "flow (curriculum)", "num"),
    ("flow_uncond", "flow (unconditional)", "num"),
    ("target_decode_numeric", "target decode, numeric", "num"),
    ("target_decode_categorical", "target decode, categorical", "num"),
    ("decode_numeric_uncond", "uncond. decode, numeric", "num"),
    ("decode_categorical_uncond", "uncond. decode, categorical", "num"),
    ("assoc_retention", "association retention", "pct"),
    ("oracle_assoc_retention", "  oracle ceiling", "pct"),
    ("assoc_error", "association error", "num"),
    ("sample_marginal_error", "marginal error", "num"),
    ("sample_detection_auc", "detection AUC", "num"),
    ("sample_std_ratio", "numeric std ratio", "num"),
)


def _report_final_validation(metrics: dict[str, float]) -> None:
    console.fields(
        (label, console.number(metrics[key], kind))
        for key, label, kind in _FINAL_HEADLINES if key in metrics
    )
    if console.verbose():
        console.blank()
        console.metric_block([("all", metrics)])
    else:
        console.note("full metrics: metrics.jsonl, or rerun with --verbose")
    console.record(stage="final", validation=metrics)


def run_flow_from_checkpoint(config: dict, checkpoint: str | Path) -> Path:
    """Retrain only the flow, preserving the fitted representation and exact splits.

    Requires the original, unchanged CSV: older checkpoints store row indices
    and row counts, but no source-content hash. Test rows are only exported.
    """
    _STAGE_RESULTS.clear()
    started = time.monotonic()
    try:
        return _run_flow_from_checkpoint(config, checkpoint, started)
    finally:
        console.close_metrics_log()


def _run_flow_from_checkpoint(config: dict, checkpoint: str | Path, started: float) -> Path:
    _validate_flow_options(config["training"])
    initialization = str(config["training"].get("flow_initialization", "fresh"))
    if initialization not in {"fresh", "checkpoint"}:
        raise ValueError("flow_initialization must be 'fresh' or 'checkpoint'")
    preserve_flow = initialization == "checkpoint"
    source = Path(checkpoint).expanduser().resolve()
    output_directory = project_path(config["output"]["directory"], config)
    destination = output_directory / config["output"]["checkpoint_name"]
    if destination.resolve() == source:
        raise ValueError("flow-only training must use a different output checkpoint")
    seed = int(config.get("seed", 17))
    training_seed = int(config["training"].get("seed", seed))
    seed_everything(training_seed)
    device = resolve_device(config.get("device", "auto"))
    precision = configure_matmul_precision(config.get("float32_matmul_precision"))
    deterministic = configure_determinism(bool(config.get("deterministic", False)))
    dot = console.glyph("dot")
    console.header("TabJEPA-Flow flow-only retraining", source.name)
    console.note("loading checkpoint and data...")
    model, preprocessor, saved_config = load_checkpoint(source, device)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    split = payload.get("split")
    if split is None:
        raise ValueError("flow-only training requires saved train/validation/test indices")
    relationship = np.asarray(payload["relationship_matrix"], dtype=np.float32)
    del payload
    flow_keys = {
        "flow_normalize_residuals", "flow_residual_whitening",
        "flow_residual_scale_floor", "flow_dropout", "flow_layers", "flow_solver",
    }
    model_config = deepcopy(saved_config["model"])
    for key, value in config["model"].items():
        if preserve_flow and value != model_config.get(key):
            raise ValueError(f"checkpoint flow initialization cannot change model.{key}")
        if key in flow_keys:
            model_config[key] = value
        elif value != model_config.get(key):
            raise ValueError(f"flow-only training cannot change model.{key}")
    data = config["data"]
    metadata = load_metadata(project_path(data["metadata_path"], config))
    current_schema, saved_schema = metadata.schema.to_dict(), preprocessor.schema.to_dict()
    for schema in (current_schema, saved_schema):
        schema["metadata"] = dict(schema["metadata"])
        schema["metadata"].pop("metadata_path", None)
    if current_schema != saved_schema:
        raise ValueError("metadata must match the checkpoint schema")
    # The fitted preprocessor comes from the checkpoint, so this key cannot take
    # effect here; refusing beats silently training on the other encoding.
    if bool(data.get("numeric_atom_runs", False)) != preprocessor.atom_runs:
        raise ValueError(
            "flow-only training cannot change data.numeric_atom_runs "
            f"(checkpoint was fitted with {preprocessor.atom_runs})"
        )
    csv_path = project_path(data["csv_path"], config)
    source_hash = source_sha256(csv_path)
    if split.get("source_sha256", source_hash) != source_hash:
        raise ValueError("source CSV fingerprint differs from the checkpoint")
    frame = load_csv_dataset(csv_path, metadata)
    if len(frame) != split.get("source_rows"):
        raise ValueError("source CSV row count differs from the checkpoint")
    indices = []
    for name in ("train_indices", "validation_indices", "test_indices"):
        selected = np.asarray(split.get(name, []))
        if (selected.size == 0 or selected.ndim != 1 or selected.dtype.kind not in "iu"
                or selected.min() < 0 or selected.max() >= len(frame)):
            raise ValueError(f"checkpoint has invalid {name}")
        indices.append(selected)
    combined = np.concatenate(indices)
    if len(np.unique(combined)) != len(combined):
        raise ValueError("checkpoint split indices must be unique and disjoint")
    train_frame, validation_frame, test_frame = [
        frame.iloc[selected].reset_index(drop=True) for selected in indices
    ]
    train_loader = _loader(preprocessor.transform(train_frame), int(data["batch_size"]),
                           True, int(data.get("num_workers", 0)))
    validation_loader = _loader(preprocessor.transform(validation_frame), int(data["batch_size"]),
                                False, int(data.get("num_workers", 0)))
    mask_sampler = MaskSampler(metadata.schema, MaskingConfig(**config["masking"]), preprocessor)
    output_config = deepcopy(config)
    output_config["model"] = model_config
    output_config["training"]["representation_epochs"] = 0
    output_config["training"]["joint_epochs"] = 0
    output_config["flow_source_checkpoint"] = str(source)
    training = _resolve_training_config(output_config["training"], len(validation_frame))
    if int(training["flow_epochs"]) <= 0:
        raise ValueError("flow-only training requires positive flow_epochs")
    reference = _build_association_reference(
        preprocessor, validation_frame, training,
        int(config["sampling"].get("refinement_rounds", 0)),
    )
    validation = _build_validation_set(validation_loader, mask_sampler, seed, reference)
    # Reset initialization and subsequent draws independently of checkpoint loading.
    seed_everything(training_seed)
    if not preserve_flow:
        model.flow = ResidualFlow(model_config).to(device)
    output_directory.mkdir(parents=True, exist_ok=True)
    holdout_path = output_directory / "holdout.csv"
    test_frame.to_csv(holdout_path, index=False)
    metrics_path = console.open_metrics_log(output_directory / "metrics.jsonl")
    console.fields([
        ("source", source),
        ("initialization", "continue the checkpoint's flow" if preserve_flow
                           else "fresh flow (representation kept)"),
        ("rows", (f"{len(train_frame):,} train {dot} {len(validation_frame):,} validation "
                 f"{dot} {len(test_frame):,} test (holdout)")),
        ("device", _device_summary(device, precision, deterministic)),
        ("flow epochs", (f"{int(training['flow_epochs'])} (max) {dot} selection "
                        f"{training.get('flow_selection', 'loss')}")),
        ("seeds", f"split {seed} {dot} training {training_seed}"),
        ("output", output_directory),
        ("metrics log", metrics_path),
    ])
    console.record(event="run_started", mode="flow_only", source=str(source),
                   initialization=initialization, train_rows=len(train_frame),
                   validation_rows=len(validation_frame), device=str(device),
                   flow_epochs=int(training["flow_epochs"]))
    updated_split = {**split, "holdout_csv": str(holdout_path), "source_csv": str(csv_path),
                     "source_sha256": source_hash}
    final_flow = train_flow(model, train_loader, mask_sampler, device, training, validation,
                            preserve_flow=preserve_flow)
    save_checkpoint(destination, model, preprocessor, relationship, output_config, updated_split)
    final_path = None
    if final_flow is not None:
        final_path = final_checkpoint_path(destination)
        _save_final_flow(model, final_flow, lambda: save_checkpoint(
            final_path, model, preprocessor, relationship, output_config, updated_split))
    elapsed = time.monotonic() - started
    console.header("Flow-only retraining complete", console.duration(elapsed))
    _run_summary([
        ("checkpoint", _checkpoint_field(destination, training)),
        ("final flow", f"{final_path}  (same model, end-of-stage flow weights)"
                       if final_path else None),
        ("holdout", holdout_path),
        ("metrics log", metrics_path),
    ])
    console.record(event="run_finished", seconds=elapsed, checkpoint=str(destination),
                   **({"final_checkpoint": str(final_path)} if final_path else {}))
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", help="Dataset config YAML (uses defaults when omitted)"
    )
    parser.add_argument(
        "--csv-path", help="Path to the dataset CSV (required without --config)"
    )
    parser.add_argument(
        "--metadata-path", help="Path to the dataset metadata YAML (required without --config)"
    )
    parser.add_argument(
        "--output-directory", help="Override the training artifact directory"
    )
    parser.add_argument(
        "--training-seed", type=int,
        help="Override training randomness while preserving the config split/validation seed",
    )
    parser.add_argument(
        "--flow-from-checkpoint",
        help="Reuse a checkpoint's representation and splits to retrain only the flow",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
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
            for key, override in (("csv_path", args.csv_path), ("metadata_path", args.metadata_path)):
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
    source_checkpoint = args.flow_from_checkpoint or config.get("flow_source_checkpoint")
    if source_checkpoint:
        run_flow_from_checkpoint(config, project_path(source_checkpoint, config))
    else:
        run(config)


if __name__ == "__main__":
    main()
