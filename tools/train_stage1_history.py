#!/usr/bin/env python3
"""Replay the historical Stage-I process boundaries and scheduler horizons.

This launches the same sequence of training runs as the original Stage-I
model, rebuilt from the retained training records.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from run_recipe import ROOT, command


def history_commands(config, history, data, output, base, through=150000):
    result = []
    for number, phase in enumerate(history["phases"]):
        phase_config = dict(config)
        stop = min(phase["stop"], through)
        phase_config["max_steps"] = phase["horizon"]
        phase_config["stop_after_steps"] = stop if stop < phase["horizon"] else 0
        milestones = ",".join(s for s in phase["milestones"].split(",") if int(s) <= stop)
        phase_config["save_steps"] = phase_config["validate_steps"] = milestones
        resume = output / "checkpoints/train_latest.pt" if number else None
        result.append(command("stage1", phase_config, data, output, base, resume=resume))
        if stop == through:
            break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage1.json")
    parser.add_argument("--through-step", type=int, choices=[75000, 150000], default=150000)
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    history = json.loads((ROOT / "configs/stage1_history.json").read_text())
    commands = history_commands(config, history, args.data_root, args.output_dir,
                                args.base_model, args.through_step)
    if args.print_only:
        for cmd in commands:
            print(shlex.join(cmd))
        return
    if (args.output_dir / "training.csv").exists() or (args.output_dir / "checkpoints").exists():
        parser.error("Historical replay requires a fresh output directory; use the underlying trainer for manual resume")
    for number, cmd in enumerate(commands, 1):
        print(f"Historical continuation phase {number}/{len(commands)}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
