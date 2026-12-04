#!/usr/bin/env python3
"""Inventory retained raw captures and recover recorded host-loop timing.

This reads the original captures. It never renames, corrects, or deletes them.
The private index can drive a later portable raw export; public tables contain
canonical IDs and relative archive paths rather than machine-specific paths.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import statistics
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    if not values:
        return None
    values = sorted(values)
    return {"count": len(values), "min": values[0], "median": statistics.median(values),
            "mean": statistics.mean(values), "max": values[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--dome-root", type=Path, required=True)
    parser.add_argument("--outdoor-root", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--measure-bytes", action="store_true",
                        help="Stat every raw frame; slower on remote filesystems. Export always hashes all bytes.")
    args = parser.parse_args()
    jobs = []
    for p in sorted(args.run_root.iterdir()):
        if p.is_dir() and p.name.isdigit():
            base = p / "sample_0001" / "ids_rotpol"
            jobs.append((f"run_{int(p.name):04d}", "run", base, p))
    for obj in sorted(args.dome_root.iterdir()):
        if obj.is_dir() and obj.name.isdigit():
            for p in sorted(obj.glob("pose_*")):
                if p.is_dir():
                    jobs.append((f"dome_obj_{int(obj.name):02d}_{p.name}", "dome", p, p))
    for p in sorted((args.outdoor_root / "raw").glob("raw_*")):
        if p.is_dir():
            jobs.append((f"outdoor_{int(p.name.split('_')[-1]):03d}", "outdoor", p, p))
    captures, files, private, timing, excluded = [], [], [], [], []
    def inventory_one(job):
        capture_id, source, base, parent = job
        raw_dir = base if source == "outdoor" else base / "raw_frames"
        frames = sorted(raw_dir.glob("raw_*.png"))
        indices = [int(p.stem.rsplit("_", 1)[1]) for p in frames]
        if indices != list(range(180)):
            excluded.append({"capture_id": capture_id, "reason": "not a complete 0..179 stack",
                             "frame_count": len(frames)})
            return
        frame_bytes = 0
        for p in frames:
            size = p.stat().st_size if args.measure_bytes else 0
            if args.measure_bytes and size <= 0:
                raise ValueError(f"Empty raw frame: {p}")
            relative = f"{source}/{capture_id}/raw_frames/{p.name}"
            files.append({"capture_id": capture_id, "relative_path": relative,
                          "frame_index": int(p.stem.rsplit("_", 1)[1]),
                          "bytes": size if args.measure_bytes else ""})
            frame_bytes += size
        metadata = []
        for name in ["angles.csv", "timing.csv", "robot_pose.json", "robot_pose.csv"]:
            candidates = [base / name, parent / name, parent / "sample_0001" / name]
            found = next((p for p in candidates if p.is_file()), None)
            if found is not None:
                target = args.release_root / "data/raw_metadata" / source / capture_id / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(found, target)
                metadata.append({"name": name, "source": str(found),
                                 "sha256": hashlib.sha256(found.read_bytes()).hexdigest()})
        time_path = base / "timing.csv"
        total = ""
        if time_path.exists():
            with time_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            if len(rows) != 180:
                raise ValueError(f"Incomplete timing log: {time_path}")
            total = sum(float(row["total_frame_s"]) for row in rows)
            timing.append({"capture_id": capture_id, "frame_count": len(rows),
                           "sum_host_frame_intervals_s": total,
                           "sum_stage_command_calls_s": sum(float(r["move_command_s"]) for r in rows),
                           "sum_post_command_sleeps_s": sum(float(r["step_sleep_s"]) for r in rows),
                           "sum_buffer_waits_s": sum(float(r["camera_wait_s"]) for r in rows),
                           "sum_inloop_raw_save_s": sum(float(r["raw_save_s"]) for r in rows)})
        captures.append({"capture_id": capture_id, "source": source, "frames": 180,
                         "raw_frame_bytes": frame_bytes if args.measure_bytes else "not measured", "angle_csv_present": (base / "angles.csv").exists(),
                         "timing_csv_present": time_path.exists(), "sum_host_frame_intervals_s": total,
                         "archive_path": f"{source}/{capture_id}.tar"})
        rgb = base / ("rgb_manual.png" if source == "run" else "rgb.png")
        if source == "outdoor":
            candidates = sorted((args.outdoor_root / "rgb").glob(f"*{capture_id[-3:]}*"))
            rgb = candidates[0] if len(candidates) == 1 else None
        private.append({"capture_id": capture_id, "source": source, "raw_dir": str(raw_dir),
                        "rgb": str(rgb) if rgb is not None and rgb.exists() else "",
                        "metadata": metadata})
    with ThreadPoolExecutor(max_workers=16) as executor:
        for n, _ in enumerate(executor.map(inventory_one, jobs), 1):
            if n % 100 == 0:
                print(f"Inventoried {n}/{len(jobs)} captures", flush=True)
    captures.sort(key=lambda r: r["capture_id"])
    files.sort(key=lambda r: r["relative_path"])
    private.sort(key=lambda r: r["capture_id"])
    timing.sort(key=lambda r: r["capture_id"])
    out = args.release_root / "manifests"
    write_csv(out / "raw_captures.csv", captures)
    write_csv(out / "raw_frames.csv", files)
    write_csv(out / "capture_timing.csv", timing)
    private_out = args.release_root / "workbench/raw_source_index.json"
    private_out.parent.mkdir(parents=True, exist_ok=True)
    private_out.write_text(json.dumps(private, indent=2) + "\n")
    summary = {"captures": len(captures), "raw_frames": len(files),
               "raw_frame_bytes": sum(row["bytes"] for row in files) if args.measure_bytes else "not remeasured; see archived August inventory",
               "source_counts": {s: sum(r["source"] == s for r in captures)
                                 for s in ["run", "dome", "outdoor"]},
               "dome_recorded_loop_seconds": stats([row["sum_host_frame_intervals_s"] for row in timing]),
               "timing_scope": "sum of recorded frame-loop intervals; excludes setup, homing, post-loop saving, polarizer removal and RGB acquisition",
               "physical_exposure_angle": "not verified by host timing; sensor timestamps and encoder readback unavailable",
               "run_and_outdoor_sweep_duration": "not logged; do not extrapolate dome timing to these captures",
               "raw_validation": "frame indices; full decode and checksums require raw export",
               "excluded": excluded + [{"capture_id": "0_LOL", "reason": "historically incomplete 62-frame run; excluded"}]}
    (out / "raw_inventory_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
