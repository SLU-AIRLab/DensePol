#!/usr/bin/env python3
"""Serialize the verified core data into portable, independent split archives."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

from package_raw import HashedReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", action="append", choices=["train", "val", "test"])
    args = parser.parse_args()
    with (args.data_root / "files.csv").open(newline="") as handle:
        files = list(csv.DictReader(handle))
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.split or ["train", "val", "test"]:
        target = args.output / f"densepol-core-{split}.tar"
        if target.exists() or target.with_suffix(".tar.partial").exists():
            raise FileExistsError(f"Inspect existing archive before replacing: {target}")
        members = [row for row in files if row["path"].startswith(split + "/")]
        with tarfile.open(target.with_suffix(".tar.partial"), "w", format=tarfile.PAX_FORMAT) as archive:
            for row in members:
                source = args.data_root / row["path"]
                info = tarfile.TarInfo("DensePol/" + row["path"])
                info.size, info.mode, info.mtime = source.stat().st_size, 0o644, 0
                with source.open("rb") as handle:
                    reader = HashedReader(handle)
                    archive.addfile(info, reader)
                    if reader.digest.hexdigest() != row["sha256"]:
                        raise ValueError(f"Payload changed since audit: {source}")
            for name in ["manifest.csv", "audit.json", "files.csv", "SHA256SUMS"]:
                data = (args.data_root / name).read_bytes()
                info = tarfile.TarInfo("DensePol/" + name)
                info.size, info.mode, info.mtime = len(data), 0o644, 0
                archive.addfile(info, io.BytesIO(data))
        os.replace(target.with_suffix(".tar.partial"), target)
        digest = hashlib.sha256()
        with target.open("rb") as handle:
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        record = {"archive": target.name, "split": split, "payload_files": len(members),
                  "bytes": target.stat().st_size, "sha256": digest.hexdigest()}
        target.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
