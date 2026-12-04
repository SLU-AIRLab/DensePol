#!/usr/bin/env python3
"""Export the 180-angle polarizer sweep behind every released pair.

There is one tar per capture. It holds every released pair cut from that
capture: up to four quadrants for an indoor capture, one pair for an outdoor
or synthetic one. Each pair is stored as

    <sample_id>/frames/000.png ... 179.png
    <sample_id>/angles.csv       (only when an angle log exists)
    <sample_id>/meta.json
    <sample_id>/checksums.json

Indoor frames are 1250x1250 crops of the 2500x2500 Bayer mosaic. The crop
offsets are even, so every frame keeps the BG Bayer phase. Outdoor frames are
already 1250x1250. Synthetic frames are 16-bit, with the intensity scale in
meta.json. Real frames are found through the raw-capture index written by
inventory_raw.py, and source files are only read. Finished archives are
verified and skipped on a rerun.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from package_raw import hash_file

CROP = 1250
FRAMES = 180
PNG_LEVEL = 3
ASSET_LIMIT = 2**31  # GitHub release assets must be under 2 GiB


def add_bytes(archive, name, blob):
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = len(blob), 0o644, 0
    archive.addfile(info, io.BytesIO(blob))
    return {"path": name.split("/", 1)[1], "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


def encode_png(frame):
    ok, blob = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, PNG_LEVEL])
    if not ok:
        raise OSError("PNG encoding failed")
    return blob.tobytes()


def source_frames(source):
    """Yield (index, frame) for the 180 analyzer frames of one source."""
    if source["kind"] == "synthetic":
        with np.load(source["path"]) as payload:
            if int(payload["n_angles"]) != FRAMES:
                raise ValueError(f"Expected {FRAMES} synthetic angles: {source['path']}")
            cube = payload["angles"]
        if cube.shape != (CROP, CROP, FRAMES) or cube.dtype != np.uint16:
            raise ValueError(f"Unexpected synthetic cube {cube.shape} {cube.dtype}")
        for i in range(FRAMES):
            yield i, np.ascontiguousarray(cube[..., i])
        return
    paths = sorted(Path(source["raw_dir"]).glob("raw_*.png"))
    if [int(p.stem.rsplit("_", 1)[1]) for p in paths] != list(range(FRAMES)):
        raise ValueError(f"Raw stack must contain exactly frame indices 0..179: {source['raw_dir']}")
    for i, path in enumerate(paths):
        frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if frame is None or frame.ndim != 2 or frame.dtype != np.uint8:
            raise ValueError(f"Expected a single-channel uint8 Bayer mosaic: {path}")
        yield i, frame


def cut(frame, pair):
    if pair["crop"] is None:
        view = frame
    else:
        y, x = pair["crop"]["y0"], pair["crop"]["x0"]
        view = frame[y : y + CROP, x : x + CROP]
    if view.shape != (CROP, CROP):
        raise ValueError(f"{pair['sample_id']}: frame crop is {view.shape}, not {CROP}x{CROP}")
    return view


def archive_name(source):
    return f"densepol-sweeps-{source['split']}-{source['id']}.tar"


def export_source(source, output):
    target = output / archive_name(source)
    record_path = output / "records" / (target.stem + ".json")
    pairs = sorted(source["pairs"], key=lambda p: p["sample_id"])
    sample_ids = [p["sample_id"] for p in pairs]
    if target.exists() and record_path.exists():
        record = json.loads(record_path.read_text())
        if record["sample_ids"] == sample_ids and record["archive_sha256"] == hash_file(target):
            return record
        raise ValueError(f"Existing archive does not match its record; inspect and remove it: {target}")
    frames = {s: [] for s in sample_ids}
    for i, frame in source_frames(source):
        for pair in pairs:
            frames[pair["sample_id"]].append(encode_png(cut(frame, pair)))
    angles = source["angles_csv"].read_bytes() if source["angles_csv"] else None
    partial = target.with_suffix(".tar.partial")
    with tarfile.open(partial, "w", format=tarfile.PAX_FORMAT) as archive:
        for pair in pairs:
            sample_id = pair["sample_id"]
            checksums = [add_bytes(archive, f"{sample_id}/frames/{i:03d}.png", blob)
                         for i, blob in enumerate(frames.pop(sample_id))]
            if angles is not None:
                checksums.append(add_bytes(archive, f"{sample_id}/angles.csv", angles))
            meta = dict(pair["meta"], frames=FRAMES, height=CROP, width=CROP)
            checksums.append(add_bytes(archive, f"{sample_id}/meta.json",
                                       (json.dumps(meta, indent=2) + "\n").encode()))
            add_bytes(archive, f"{sample_id}/checksums.json", (json.dumps(checksums, indent=2) + "\n").encode())
    size = partial.stat().st_size
    if size >= ASSET_LIMIT:
        raise ValueError(f"{target.name} is {size} bytes, over the 2 GiB release asset limit")
    os.replace(partial, target)
    record = {"archive": target.name, "split": source["split"], "source_id": source["id"],
              "sample_ids": sample_ids, "origins": [p["meta"]["origin"] for p in pairs],
              "archive_bytes": size, "archive_sha256": hash_file(target)}
    record_path.parent.mkdir(exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def build_sources(args):
    with args.provenance.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (args.data_root / "manifest.csv").open(newline="") as handle:
        frozen = {r["sample_id"]: r["logical_split"] for r in csv.DictReader(handle)}
    if {r["sample_id"]: r["logical_split"] for r in rows} != frozen:
        raise ValueError("Provenance and dataset manifest disagree on samples or splits")
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [r for r in rows if r["sample_id"] in wanted]
        if {r["sample_id"] for r in rows} != wanted:
            raise ValueError("Requested sample IDs missing from provenance")
    captures = {c["capture_id"]: c for c in json.loads(args.index.read_text())}
    with args.synthetic_manifest.open(newline="") as handle:
        cubes = {r["sample_id"]: r for r in csv.DictReader(handle)}
    sources = defaultdict(lambda: {"pairs": []})
    for row in rows:
        meta = {"sample_id": row["sample_id"], "split": row["logical_split"], "origin": row["origin"],
                "group_id": row["group_id"], "mapping_evidence": row["mapping_evidence"]}
        crop = None
        if row["origin"] == "synth":
            cube = cubes[row["sample_id"]]
            path = args.synth_root / Path(cube["relative_path"]).name
            if path.stat().st_size != int(cube["bytes"]):
                raise ValueError(f"Synthetic cube differs from the inventory: {path}")
            with np.load(path) as payload:
                scale = float(payload["scale"])
            source = sources[row["sample_id"]]
            source.update(id=row["sample_id"], kind="synthetic", path=path, angles_csv=None)
            meta.update(source_id=row["synthetic_scene_id"], crop=None,
                        pixel_format="uint16 linear intensity; intensity = value / 65535 * intensity_scale",
                        intensity_scale=scale, angles="nominal: frame i is i degrees")
        else:
            capture = captures[row["raw_capture_id"]]
            angles_csv = next((Path(m["source"]) for m in capture["metadata"] if m["name"] == "angles.csv"), None)
            if row["crop_y0"]:
                crop = {"y0": int(row["crop_y0"]), "x0": int(row["crop_x0"])}
                if crop["y0"] % 2 or crop["x0"] % 2:
                    raise ValueError(f"Odd crop offset would shift the Bayer phase: {row['sample_id']}")
            source = sources[row["raw_capture_id"]]
            source.update(id=row["raw_capture_id"], kind="raw", raw_dir=capture["raw_dir"], angles_csv=angles_csv)
            meta.update(source_id=row["raw_capture_id"], quadrant=row["quadrant"] or None, crop=crop,
                        pixel_format="uint8 Bayer mosaic; demosaic with cv2.COLOR_BayerBG2BGR",
                        angles="angles.csv" if angles_csv else "nominal: frame i is i degrees (no angle log)")
        if source.setdefault("split", row["logical_split"]) != row["logical_split"]:
            raise ValueError(f"Capture {source['id']} has pairs in more than one split")
        source["pairs"].append({"sample_id": row["sample_id"], "crop": crop, "meta": meta})
    return sorted(sources.values(), key=lambda s: s["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True,
                        help="Raw-capture index JSON written by inventory_raw.py")
    parser.add_argument("--synth-root", type=Path, required=True,
                        help="Directory holding the synthetic angle cubes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--provenance", type=Path, default=Path("manifests/sample_provenance.csv"))
    parser.add_argument("--synthetic-manifest", type=Path, default=Path("manifests/synthetic_cubes.csv"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sample-id", action="append", default=[],
                        help="Export only these pairs (repeatable); their captures' archives hold only them")
    args = parser.parse_args()
    sources = build_sources(args)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(args.workers) as executor:
        futures = [executor.submit(export_source, s, args.output) for s in sources]
        for future in as_completed(futures):
            records.append(future.result())
            print(f"Exported {len(records)}/{len(sources)} captures", flush=True)
    index = [{"sample_id": s, "split": r["split"], "origin": o, "archive": r["archive"]}
             for r in records for s, o in zip(r["sample_ids"], r["origins"])]
    with (args.output / "densepol-sweeps-index.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["sample_id", "split", "origin", "archive"])
        writer.writeheader()
        writer.writerows(sorted(index, key=lambda r: r["sample_id"]))


if __name__ == "__main__":
    main()
