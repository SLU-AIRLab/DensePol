#!/usr/bin/env python3
"""Pack the image pairs into tar archives small enough for GitHub release assets.

Each archive holds whole pairs from one split, stored under the same paths as
in data/processed (train/RGB/..., train/Polarized_encoded/...), along with the
manifest and checksum files. Extracting every archive into one directory
rebuilds data/processed. Each image is checked against files.csv as it is
written. Finished archives are verified and skipped on a rerun.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import tarfile
from pathlib import Path

from package_raw import HashedReader, hash_file

ASSET_LIMIT = 2**31  # GitHub release assets must be under 2 GiB
METADATA = ["manifest.csv", "files.csv", "SHA256SUMS", "audit.json"]
TAR_END = 10240  # end-of-archive blocks plus record padding


def member_bytes(size):
    """Upper bound on the bytes one regular file adds to a tar archive."""
    return 1536 + -(-size // 512) * 512


def plan_shards(pairs, max_bytes, overhead):
    """Split an ordered list of (sample_id, [file sizes]) into consecutive shards."""
    shards, current, used = [], [], overhead
    for sample_id, sizes in pairs:
        size = sum(member_bytes(s) for s in sizes)
        if overhead + size > max_bytes:
            raise ValueError(f"{sample_id} does not fit in one archive")
        if current and used + size > max_bytes:
            shards.append(current)
            current, used = [], overhead
        current.append(sample_id)
        used += size
    if current:
        shards.append(current)
    return shards


def add_file(archive, name, source, expected_sha256=None):
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = source.stat().st_size, 0o644, 0
    with source.open("rb") as handle:
        reader = HashedReader(handle)
        archive.addfile(info, reader)
    if expected_sha256 and reader.digest.hexdigest() != expected_sha256:
        raise ValueError(f"Checksum differs from files.csv: {source}")


def write_shard(data_root, output, name, split, rows, files):
    target = output / name
    record_path = output / "records" / (target.stem + ".json")
    sample_ids = [r["sample_id"] for r in rows]
    if target.exists() and record_path.exists():
        record = json.loads(record_path.read_text())
        if record["sample_ids"] == sample_ids and record["archive_sha256"] == hash_file(target):
            return record
        raise ValueError(f"Existing archive does not match its record; inspect and remove it: {target}")
    partial = target.with_suffix(".tar.partial")
    with tarfile.open(partial, "w", format=tarfile.PAX_FORMAT) as archive:
        for meta_name in METADATA:
            add_file(archive, meta_name, data_root / meta_name)
        for row in rows:
            for column in ["rgb_path", "encoded_path"]:
                path = row[column]
                add_file(archive, path, data_root / path, files[path]["sha256"])
    size = partial.stat().st_size
    if size >= ASSET_LIMIT:
        raise ValueError(f"{name} is {size} bytes, over the 2 GiB release asset limit")
    os.replace(partial, target)
    record = {"archive": name, "split": split, "pairs": len(rows), "sample_ids": sample_ids,
              "archive_bytes": size, "archive_sha256": hash_file(target)}
    record_path.parent.mkdir(exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", action="append", choices=["train", "val", "test"])
    parser.add_argument("--max-bytes", type=int, default=1_900_000_000,
                        help="Largest archive to write (default 1.9 GB, under GitHub's 2 GiB limit)")
    args = parser.parse_args()
    if args.max_bytes >= ASSET_LIMIT:
        parser.error("--max-bytes must stay under 2 GiB")
    with (args.data_root / "files.csv").open(newline="") as handle:
        files = {row["path"]: row for row in csv.DictReader(handle)}
    with (args.data_root / "manifest.csv").open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    overhead = TAR_END + sum(member_bytes((args.data_root / n).stat().st_size) for n in METADATA)
    args.output.mkdir(parents=True, exist_ok=True)
    index = []
    for split in args.split or ["train", "val", "test"]:
        rows = sorted((r for r in manifest if r["logical_split"] == split), key=lambda r: r["sample_id"])
        by_id = {r["sample_id"]: r for r in rows}
        pairs = [(r["sample_id"], [int(files[r[c]]["bytes"]) for c in ["rgb_path", "encoded_path"]])
                 for r in rows]
        shards = plan_shards(pairs, args.max_bytes, overhead)
        for number, sample_ids in enumerate(shards, 1):
            name = f"densepol-pairs-{split}-{number:02d}-of-{len(shards):02d}.tar"
            record = write_shard(args.data_root, args.output, name, split,
                                 [by_id[s] for s in sample_ids], files)
            index += [{"sample_id": s, "split": split, "archive": name} for s in sample_ids]
            print(f"{name}: {record['pairs']} pairs, {record['archive_bytes'] / 1e9:.2f} GB", flush=True)
    with (args.output / "densepol-pairs-index.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["sample_id", "split", "archive"])
        writer.writeheader()
        writer.writerows(sorted(index, key=lambda r: r["sample_id"]))


if __name__ == "__main__":
    main()
