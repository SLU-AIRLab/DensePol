#!/usr/bin/env python3
"""Recover crop coordinates and individual outdoor capture IDs from saved mappings."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

QUADRANTS = {"top_left": (0, 0), "top_right": (0, 1250),
             "bottom_left": (1250, 0), "bottom_right": (1250, 1250)}


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pool-mapping", type=Path, required=True)
    parser.add_argument("--outdoor-provenance", type=Path,
                        default=Path(__file__).resolve().parents[1] / "manifests/outdoor_mapping.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pool = {r["filename"]: r for r in read_csv(args.pool_mapping)}
    outdoor = {r["dst_name"]: r for r in read_csv(args.outdoor_provenance)}
    output = []
    for row in read_csv(args.manifest):
        name = row["dst_name"]
        crop, top, left, capture, evidence = "", "", "", "", ""
        if row["origin"] == "pool":
            original = name.removeprefix("cleaned_")
            saved = pool[original]
            if row["group_id"] != f"pool_pose_{int(saved['pose_id']):04d}":
                raise ValueError(f"Pool group mismatch: {name}")
            crop, top, left = saved["quadrant_name"], int(saved["y0"]), int(saved["x0"])
            capture = f"run_{int(saved['pose_id']):04d}"
            evidence = "saved pool quadrant mapping"
        elif row["origin"] == "dome":
            crop = row["quadrant"]
            top, left = QUADRANTS[crop]
            capture = row["source_capture_id"]
            evidence = "frozen RGB-content-matched dome manifest"
        elif row["origin"] == "additional":
            saved = outdoor[name]
            if saved["group_id"] != row["group_id"] or saved["logical_split"] != row["logical_split"]:
                raise ValueError(f"Outdoor provenance mismatch: {name}")
            number = int(saved["outdoor_id"])
            capture = f"outdoor_{number:03d}"
            evidence = "outdoor one-to-one ID mapping; independently audited July 2026"
        else:
            evidence = "synthetic scene ID; no physical analyzer acquisition"
        output.append({"sample_id": Path(name).stem, "logical_split": row["logical_split"],
                       "origin": row["origin"], "group_id": row["group_id"],
                       "raw_capture_id": capture, "quadrant": crop,
                       "crop_y0": top, "crop_x0": left,
                       "crop_height": 1250 if crop else "", "crop_width": 1250 if crop else "",
                       "synthetic_seed": row["synthetic_seed"],
                       "synthetic_scene_id": row["synthetic_scene_id"], "mapping_evidence": evidence})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"Recovered provenance for {len(output)} pairs", flush=True)


if __name__ == "__main__":
    main()
