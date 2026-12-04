#!/usr/bin/env python3
"""Select a model checkpoint from validation metrics only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", required=True)
    parser.add_argument("--steps", required=True, help="Comma-separated optimizer steps")
    parser.add_argument("--metric", default="aolp_masked_deg")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.eval_root)
    records = []
    for step in (int(value) for value in args.steps.split(",") if value.strip()):
        path = root / f"eval_val_step{step}_tile1024_ov256" / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        metrics = json.loads(path.read_text())
        if args.metric not in metrics:
            raise KeyError(f"{args.metric!r} missing from {path}")
        records.append({"step": step, "value": float(metrics[args.metric]), "metrics": metrics})

    best = min(records, key=lambda record: (record["value"], record["step"]))
    result = {
        "selection_split": "val",
        "selection_metric": args.metric,
        "best_step": best["step"],
        "best_value": best["value"],
        "candidates": records,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Selected step {best['step']} by validation {args.metric}="
        f"{best['value']:.6f}"
    )


if __name__ == "__main__":
    main()
