#!/usr/bin/env python3
"""Materialize the frozen DensePol split without changing its source files.

The output has ordinary files, relative paths, byte checksums, and an audited
manifest. Historical Lotus predictions are deliberately a separate optional tier.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = {"train": 1592, "val": 226, "test": 200}
COUNTS = {"pool": 1031, "dome": 753, "additional": 204, "synth": 30}
METADATA = ["origin", "group_id", "group_unit", "source_capture_id", "object_id",
            "pose_id", "quadrant", "synthetic_seed", "synthetic_scene_id",
            "split_rank_sha256", "decoded_rgb_sha256"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded_hash(image):
    # Match the historical builder's OpenCV/BGR hash convention exactly.
    image = np.ascontiguousarray(image)
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode("ascii"))
    digest.update(str(image.dtype).encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_assignment(rows):
    if Counter(row["logical_split"] for row in rows) != Counter(SPLITS):
        raise ValueError("Source split counts differ from the frozen paper split")
    if Counter(row["origin"] for row in rows) != Counter(COUNTS):
        raise ValueError("Source collection counts differ from the frozen paper split")
    for key in ("group_id", "source_capture_id", "decoded_rgb_sha256"):
        partitions = defaultdict(set)
        for row in rows:
            partitions[row[key]].add(row["logical_split"])
        leaks = [value for value, splits in partitions.items() if len(splits) != 1]
        if leaks:
            raise ValueError(f"Cross-split {key}: {leaks[:5]}")
    if len({row["dst_name"] for row in rows}) != len(rows):
        raise ValueError("Duplicate destination filenames")


def copy_verified(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError(f"Refusing output symlink: {target}")
    if target.exists():
        if os.path.samefile(source, target):
            return sha256(target), target.stat().st_size
        expected = sha256(source)
        if sha256(target) != expected:
            raise ValueError(f"Existing destination differs: {target}")
    else:
        # Hard links are ordinary, self-contained files and serialize portably.
        # They avoid duplicating the frozen bytes on a shared research filesystem.
        # Never edit or chmod the output: it shares its inode with the source.
        try:
            os.link(source.resolve(), target)
        except OSError:
            pass
        else:
            return sha256(target), target.stat().st_size
        partial = target.with_name(target.name + ".partial")
        if partial.exists():
            raise ValueError(f"Incomplete prior copy needs inspection: {partial}")
        shutil.copyfile(source, partial, follow_symlinks=True)
        expected = sha256(source)
        if sha256(partial) != expected:
            raise ValueError(f"Copy verification failed: {target}")
        os.replace(partial, target)
    return expected, target.stat().st_size


def materialize(row, source_root, output, include_normals):
    split, name = row["logical_split"], row["dst_name"]
    if Path(name).name != name or split not in SPLITS:
        raise ValueError("Unsafe source manifest path")
    result = {"sample_id": Path(name).stem, "logical_split": split, "dst_name": name}
    result.update({key: row.get(key, "") for key in METADATA})
    files = []
    for modality, column, key in [("RGB", "src_rgb", "rgb"),
                                   ("Polarized_encoded", "src_encoded", "encoded")]:
        relative = Path(split) / modality / name
        target = output / relative
        original = source_root / relative
        if original.resolve() != Path(row[column]).resolve():
            # Both may be byte-equivalent files, but require evidence before using them.
            if sha256(original) != sha256(row[column]):
                raise ValueError(f"Manifest/tree mismatch: {original}")
        digest, size = copy_verified(original, target)
        with Image.open(target) as handle:
            image = np.asarray(handle)
        if image.shape != (1250, 1250, 3) or image.dtype != np.uint8:
            raise ValueError(f"Unexpected decoded shape/type: {target}")
        if key == "rgb" and decoded_hash(image[..., ::-1]) != row["decoded_rgb_sha256"]:
            raise ValueError(f"Frozen decoded RGB hash mismatch: {name}")
        result.update({f"{key}_path": relative.as_posix(), f"{key}_sha256": digest})
        files.append({"path": relative.as_posix(), "sha256": digest, "bytes": size})
    if include_normals:
        relative = Path(split) / "teacher_normals" / (Path(name).stem + ".npy")
        digest, size = copy_verified(row["src_normals"], output / relative)
        result["teacher_normals_path"] = relative.as_posix()
        files.append({"path": relative.as_posix(), "sha256": digest, "bytes": size})
    result.update({"height": 1250, "width": 1250, "storage_dtype": "uint8"})
    return result, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-teacher-normals", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.source.resolve() == args.output.resolve():
        parser.error("Use positive workers and an output separate from the source")
    with (args.source / "manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    check_assignment(rows)
    results, files = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = executor.map(lambda row: materialize(row, args.source, args.output,
                            args.include_teacher_normals), rows)
        for count, (result, sample_files) in enumerate(jobs, 1):
            results.append(result)
            files.extend(sample_files)
            if count % 100 == 0 or count == len(rows):
                print(f"Verified {count}/{len(rows)} pairs", flush=True)
    results.sort(key=lambda row: (row["logical_split"], row["dst_name"]))
    files.sort(key=lambda row: row["path"])
    write_csv(args.output / "manifest.csv", results)
    write_csv(args.output / "files.csv", files)
    with (args.output / "SHA256SUMS").open("w") as handle:
        for row in files:
            handle.write(f"{row['sha256']}  {row['path']}\n")
    summary = {"schema": "densepol_release_core_v1", "pairs": len(rows),
               "files": len(files), "bytes": sum(row["bytes"] for row in files),
               "split_counts": SPLITS, "origin_counts": COUNTS,
               "source_manifest_sha256": sha256(args.source / "manifest.csv"),
               "release_manifest_sha256": sha256(args.output / "manifest.csv"),
               "physical_groups": len({row["group_id"] for row in rows}),
               "decoded_rgb_unique": len({row["decoded_rgb_sha256"] for row in rows}),
               "group_leakage": 0, "capture_leakage": 0, "decoded_rgb_leakage": 0,
               "storage": "ordinary files; hard linked where possible; byte-identical to frozen source; do not edit in place",
               "teacher_normals": "model predictions, not measured geometry" if
                    args.include_teacher_normals else "excluded; not used by RGB-to-polarization training",
               "licenses": "pending author selection"}
    (args.output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
