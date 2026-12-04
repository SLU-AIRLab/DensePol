#!/usr/bin/env python3
"""Run a frozen training configuration with local paths supplied explicitly."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command(stage, config, data, output, base=None, coarse=None, resume=None):
    config = dict(config)
    config.update(data_root=str(data), output_dir=str(output))
    if stage == "stage1":
        if base is None:
            raise ValueError("Stage I requires --base-model pointing to the licensed SD2.1 snapshot")
        config["base_model"] = str(base)
        config["resume"] = str(resume) if resume else ""
        script = "scripts/train_stage1.py"
    else:
        if coarse is None:
            raise ValueError("Stage II requires --coarse-root containing train/ and val/ predictions")
        config["coarse_root"] = [str(coarse)]
        script = "scripts/train_stage2.py"
    result = [sys.executable, str(ROOT / script)]
    for key, value in config.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            result.append(flag)
        elif value is False:
            optional_booleans = ({"domain_balanced", "learn_timestep", "save_resume"}
                                 if stage == "stage1" else
                                 {"horizontal_flip", "gated", "domain_balanced"})
            if key in optional_booleans:
                result.append("--no-" + key.replace("_", "-"))
        elif value is None or value == "":
            continue
        elif isinstance(value, list):
            for item in value:
                result.extend([flag, str(item)])
        else:
            result.extend([flag, str(value)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["stage1", "stage2_dolp"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--coarse-root", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--config", type=Path,
                        help="Use an explicit configuration, e.g. a prepared ablation")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    config = json.loads((args.config or ROOT / "configs" / (args.stage + ".json")).read_text())
    try:
        cmd = command(args.stage, config, args.data_root, args.output_dir,
                      args.base_model, args.coarse_root, args.resume)
    except ValueError as error:
        parser.error(str(error))
    if args.print_only:
        import shlex
        print(shlex.join(cmd))
    else:
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
