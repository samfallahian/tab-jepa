"""Generate unconditional synthetic rows from a TabJEPA-Flow checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tabjepa.checkpoint import load_checkpoint
from tabjepa.constraints import ConstraintEngine
from tabjepa.data.preprocessing import EncodedTable
from tabjepa.device import resolve_device, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--rows", type=int, default=100)
    parser.add_argument("--output", default="outputs/synthetic.csv")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--flow-steps", type=int)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.rows <= 0:
        raise ValueError("--rows must be positive")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    model, preprocessor, config = load_checkpoint(args.checkpoint, device)
    steps = args.flow_steps or int(config["sampling"]["flow_steps"])
    values, states = model.sample_unconditional(args.rows, device, steps)
    encoded = EncodedTable(
        values.cpu().numpy().astype(np.float32),
        states.cpu().numpy().astype(np.int64),
        tuple(preprocessor.schema.column_names),
    )
    frame = preprocessor.inverse_transform(encoded)
    frame, report = ConstraintEngine(preprocessor.schema).validate_and_repair(frame)
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    print(
        f"generated={len(frame):,} device={device} flow_steps={steps} output={output_path} "
        f"constraint_repairs={report.violations_before_repair}"
    )


if __name__ == "__main__":
    main()
