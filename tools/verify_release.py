#!/usr/bin/env python3
"""Verify the prepared core split and public-source syntax without GPU imports."""
from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXCLUDED = {".git", "data", "checkpoints", "artifacts", "outputs", "workbench", "__pycache__"}


def source_files(root):
    for path in root.iterdir():
        if path.name in EXCLUDED or path.is_symlink():
            continue
        if path.is_dir():
            yield from source_files(path)
        elif path.is_file():
            yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    count = 0
    for path in source_files(args.root):
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=str(path))
            count += 1
    result = {"python_sources_parsed": count}
    if not args.source_only:
        core = args.root / "data/processed"
        audit = json.loads((core / "audit.json").read_text())
        with (core / "manifest.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        expected = {"train": 1592, "val": 226, "test": 200}
        if Counter(r["logical_split"] for r in rows) != Counter(expected):
            raise ValueError("Unexpected release split")
        for key in ["group_id", "source_capture_id", "decoded_rgb_sha256"]:
            partitions = defaultdict(set)
            for row in rows:
                partitions[row[key]].add(row["logical_split"])
            if any(len(splits) != 1 for splits in partitions.values()):
                raise ValueError(f"Cross-split leakage in {key}")
        def check_payload(row):
            for column in ["rgb_path", "encoded_path"]:
                relative = Path(row[column])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Nonportable payload path")
                path = core / relative
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Missing or symlink payload: {path}")
        with ThreadPoolExecutor(max_workers=32) as executor:
            list(executor.map(check_payload, rows))
        if audit["source_manifest_sha256"] != "17a7456d005a056b8dc1aedfec81b7fb8a2c90985d6e22dbe4811150ac3396d9":
            raise ValueError("Source manifest changed")
        result.update(pairs=len(rows), core_files=2 * len(rows), groups=audit["physical_groups"],
                      split_counts=expected, payload_checksums="verified during preparation")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
