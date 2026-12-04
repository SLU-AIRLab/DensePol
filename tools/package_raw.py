#!/usr/bin/env python3
"""Export canonical per-capture raw archives from the private inventory.

Each tar includes 180 frames, available capture metadata, and paired RGB if
recoverable. File hashes are computed from the bytes written to the archive.
No source files are changed. Existing complete exports are verified before reuse.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path


class HashedReader:
    def __init__(self, handle):
        self.handle = handle
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        data = self.handle.read(size)
        self.digest.update(data)
        return data


def hash_file(path):
    with path.open("rb") as handle:
        reader = HashedReader(handle)
        while reader.read(4 * 1024 * 1024):
            pass
    return reader.digest.hexdigest()


def export_capture(capture, output):
    target = output / capture["source"] / (capture["capture_id"] + ".tar")
    record_path = target.with_suffix(".json")
    if target.exists():
        record = json.loads(record_path.read_text())
        if record["archive_sha256"] != hash_file(target):
            raise ValueError(f"Existing archive checksum mismatch: {target}")
        return record
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".tar.partial")
    if partial.exists():
        raise ValueError(f"Inspect incomplete export before retrying: {partial}")
    members = [(p, "raw_frames/" + p.name) for p in sorted(Path(capture["raw_dir"]).glob("raw_*.png"))]
    if [int(p.stem.rsplit("_", 1)[1]) for p, _ in members] != list(range(180)):
        raise ValueError("Raw stack must contain exactly frame indices 0..179")
    members += [(Path(m["source"]), m["name"]) for m in capture["metadata"]]
    if capture["rgb"]:
        members.append((Path(capture["rgb"]), "rgb.png"))
    checksums = []
    with tarfile.open(partial, "w", format=tarfile.PAX_FORMAT) as archive:
        for source, name in members:
            info = tarfile.TarInfo(capture["capture_id"] + "/" + name)
            info.size = source.stat().st_size
            info.mode = 0o644
            info.mtime = 0
            with source.open("rb") as handle:
                reader = HashedReader(handle)
                archive.addfile(info, reader)
                checksums.append({"path": name, "bytes": info.size, "sha256": reader.digest.hexdigest()})
        blob = (json.dumps(checksums, indent=2) + "\n").encode()
        info = tarfile.TarInfo(capture["capture_id"] + "/checksums.json")
        info.size, info.mode, info.mtime = len(blob), 0o644, 0
        archive.addfile(info, io.BytesIO(blob))
    os.replace(partial, target)
    record = {"capture_id": capture["capture_id"], "archive": target.relative_to(output).as_posix(),
              "archive_sha256": hash_file(target), "archive_bytes": target.stat().st_size,
              "files": checksums}
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-id", action="append", default=[])
    args = parser.parse_args()
    captures = json.loads(args.index.read_text())
    if args.capture_id:
        wanted = set(args.capture_id)
        captures = [c for c in captures if c["capture_id"] in wanted]
        if {c["capture_id"] for c in captures} != wanted:
            parser.error("Requested capture IDs missing from index")
    records = []
    for i, capture in enumerate(captures, 1):
        records.append(export_capture(capture, args.output))
        print(f"Exported {i}/{len(captures)}: {capture['capture_id']}", flush=True)
    filename = "selected_archives.json" if args.capture_id else "archives.json"
    (args.output / filename).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
