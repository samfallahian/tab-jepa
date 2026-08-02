"""Train TabJEPA-Flow from a CSV file and dataset metadata."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tabjepa.checkpoint import save_checkpoint
from tabjepa.config import load_config, project_path
from tabjepa.constraints import ConstraintEngine
from tabjepa.data.csv_loader import load_csv_dataset
from tabjepa.data.dataset import TabularTensorDataset
from tabjepa.data.metadata import load_metadata
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.device import available_devices, resolve_device, seed_everything
from tabjepa.masking import MaskingConfig, MaskSampler
from tabjepa.models.model import TabJEPAFlowModel
from tabjepa.relationships import learn_relationship_matrix


def _split_indices(
    rows: int, validation_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    indices = generator.permutation(rows)
    validation_rows = max(1, int(rows * validation_fraction))
    return indices[validation_rows:], indices[:validation_rows]


def _limit(indices: np.ndarray, maximum: int | None) -> np.ndarray:
    return indices if maximum is None else indices[: int(maximum)]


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
    )


def _weighted_representation_loss(losses: dict[str, torch.Tensor], config: dict) -> torch.Tensor:
    return (
        float(config["lambda_jepa"]) * losses["jepa"]
        + float(config["lambda_decode"]) * losses["decode"]
        + float(config["lambda_missing"]) * losses["missing"]
    )


def _format_metrics(metrics: dict[str, float]) -> str:
    return " ".join(f"{name}={value:.4f}" for name, value in metrics.items())


def _average(metrics: list[dict[str, float]]) -> dict[str, float]:
    if not metrics:
        return {}
    return {key: float(np.mean([item[key] for item in metrics])) for key in metrics[0]}


def train_representation(
    model: TabJEPAFlowModel,
    loader: DataLoader,
    mask_sampler: MaskSampler,
    device: torch.device,
    config: dict,
) -> None:
    epochs = int(config["representation_epochs"])
    if epochs <= 0:
        return
    parameters = [
        *model.jepa.online_tokenizer.parameters(),
        *model.jepa.online_encoder.parameters(),
        *model.jepa.predictor.parameters(),
        *model.decoder.parameters(),
    ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    total_steps = max(1, epochs * len(loader))
    completed_steps = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_metrics: list[dict[str, float]] = []
        started = time.monotonic()
        for values, states in loader:
            values, states = values.to(device), states.to(device)
            target_mask = mask_sampler.sample(values)
            losses = model.representation_losses(values, states, target_mask)
            total = _weighted_representation_loss(losses, config)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, float(config["gradient_clip_norm"]))
            optimizer.step()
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
        print(
            f"representation epoch={epoch}/{epochs} seconds={time.monotonic() - started:.1f} "
            + _format_metrics(_average(epoch_metrics))
        )


def train_flow(
    model: TabJEPAFlowModel,
    loader: DataLoader,
    mask_sampler: MaskSampler,
    device: torch.device,
    config: dict,
) -> None:
    epochs = int(config["flow_epochs"])
    if epochs <= 0:
        return
    model.jepa.eval()
    model.decoder.eval()
    parameters = list(model.flow.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    for epoch in range(1, epochs + 1):
        model.flow.train()
        losses: list[float] = []
        started = time.monotonic()
        for values, states in loader:
            values, states = values.to(device), states.to(device)
            target_mask = mask_sampler.sample(values)
            loss = model.flow_loss(values, states, target_mask, backbone_grad=False)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, float(config["gradient_clip_norm"]))
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(
            f"flow epoch={epoch}/{epochs} seconds={time.monotonic() - started:.1f} "
            f"flow={np.mean(losses):.4f}"
        )


def train_joint(
    model: TabJEPAFlowModel,
    loader: DataLoader,
    mask_sampler: MaskSampler,
    device: torch.device,
    config: dict,
) -> None:
    epochs = int(config.get("joint_epochs", 0))
    if epochs <= 0:
        return
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(config["joint_learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    for epoch in range(1, epochs + 1):
        model.train()
        metrics: list[dict[str, float]] = []
        started = time.monotonic()
        for values, states in loader:
            values, states = values.to(device), states.to(device)
            target_mask = mask_sampler.sample(values)
            representation = model.representation_losses(values, states, target_mask)
            flow = model.flow_loss(values, states, target_mask, backbone_grad=True)
            total = (
                _weighted_representation_loss(representation, config)
                + float(config["lambda_flow"]) * flow
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, float(config["gradient_clip_norm"]))
            optimizer.step()
            model.jepa.update_target(float(config["ema_end"]))
            metrics.append(
                {
                    **{name: float(value.detach().cpu()) for name, value in representation.items()},
                    "flow": float(flow.detach().cpu()),
                }
            )
        print(
            f"joint epoch={epoch}/{epochs} seconds={time.monotonic() - started:.1f} "
            + _format_metrics(_average(metrics))
        )


@torch.no_grad()
def validate(
    model: TabJEPAFlowModel,
    loader: DataLoader,
    mask_sampler: MaskSampler,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    metrics: list[dict[str, float]] = []
    for values, states in loader:
        values, states = values.to(device), states.to(device)
        target_mask = mask_sampler.sample(values)
        representation = model.representation_losses(values, states, target_mask)
        flow = model.flow_loss(values, states, target_mask, backbone_grad=False)
        metrics.append(
            {
                **{name: float(value.detach().cpu()) for name, value in representation.items()},
                "flow": float(flow.detach().cpu()),
            }
        )
    return _average(metrics)


def run(config: dict) -> Path:
    seed = int(config.get("seed", 17))
    seed_everything(seed)
    device = resolve_device(config.get("device", "auto"))
    print(f"device={device} availability={available_devices()}")

    data_config = config["data"]
    csv_path = project_path(data_config["csv_path"])
    metadata_path = project_path(data_config["metadata_path"])
    dataset_metadata = load_metadata(metadata_path)
    frame = load_csv_dataset(csv_path, dataset_metadata)
    train_indices, validation_indices = _split_indices(
        len(frame), float(data_config["validation_fraction"]), seed
    )
    train_indices = _limit(train_indices, data_config.get("max_train_rows"))
    validation_indices = _limit(validation_indices, data_config.get("max_validation_rows"))
    train_frame = frame.iloc[train_indices].reset_index(drop=True)
    validation_frame = frame.iloc[validation_indices].reset_index(drop=True)
    schema = dataset_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(train_frame)
    train_encoded = preprocessor.transform(train_frame)
    validation_encoded = preprocessor.transform(validation_frame)
    relationship_matrix = learn_relationship_matrix(
        train_encoded, schema, top_k=int(data_config["relationship_top_k"])
    )
    print(
        f"dataset={schema.name} rows train={len(train_frame):,} "
        f"validation={len(validation_frame):,} "
        f"columns={len(schema.features)}"
    )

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
    mask_sampler = MaskSampler(schema, MaskingConfig(**config["masking"]))
    relationship_tensor = torch.from_numpy(relationship_matrix)
    model = TabJEPAFlowModel(schema, preprocessor, relationship_tensor, config["model"]).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters={parameter_count:,}")

    train_representation(model, train_loader, mask_sampler, device, config["training"])
    train_flow(model, train_loader, mask_sampler, device, config["training"])
    train_joint(model, train_loader, mask_sampler, device, config["training"])
    validation = validate(model, validation_loader, mask_sampler, device)
    print("validation " + _format_metrics(validation))

    output_config = config["output"]
    output_directory = project_path(output_config["directory"])
    checkpoint_path = output_directory / output_config["checkpoint_name"]
    save_checkpoint(checkpoint_path, model, preprocessor, relationship_matrix, config)

    model.eval()
    sampled_values, sampled_states = model.sample_unconditional(
        rows=8,
        device=device,
        flow_steps=int(config["sampling"]["flow_steps"]),
    )
    sample_encoded = EncodedTable(
        sampled_values.cpu().numpy().astype(np.float32),
        sampled_states.cpu().numpy().astype(np.int64),
        tuple(schema.column_names),
    )
    sample_frame = preprocessor.inverse_transform(sample_encoded)
    sample_frame, report = ConstraintEngine(schema).validate_and_repair(sample_frame)
    output_directory.mkdir(parents=True, exist_ok=True)
    preview_path = output_directory / "preview.csv"
    sample_frame.to_csv(preview_path, index=False)
    print(f"checkpoint={checkpoint_path}")
    print(f"preview={preview_path} constraint_repairs={report.violations_before_repair}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/adult.yaml")
    parser.add_argument("--csv-path", help="Override data.csv_path from the configuration")
    parser.add_argument(
        "--metadata-path", help="Override data.metadata_path from the configuration"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.csv_path:
        config["data"]["csv_path"] = args.csv_path
    if args.metadata_path:
        config["data"]["metadata_path"] = args.metadata_path
    run(config)


if __name__ == "__main__":
    main()
