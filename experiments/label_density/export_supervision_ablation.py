#!/usr/bin/env python3
"""Build label sets for the dense-supervision ablation: does N=4 vs N=90 supervision
change what a model learns?

The naive design -- train on 4-angle labels, evaluate against the 180-view fit --
is circular, because the 180-view reference contains the 4 angles used for
training. This script avoids that by splitting the sweep into two disjoint
angle halves:

    half A (even indices, 90 angles)  ->  TRAINING labels
        n4   : 4 angles from A at ~45 deg spacing   (the DoFP-equivalent budget)
        n8   : 8 angles  at ~22.5 deg
        n16  : 16 angles at ~11.25 deg
        n32  : 32 angles at ~5.6 deg
        n90  : all 90 angles of A                   (the dense budget)
    half B (odd indices, 90 angles)   ->  EVALUATION reference, never trained on

Both training conditions are therefore scored against a reference that shares
zero measurements with either of them. The paper's own convergence result (a
90-view fit sits 2.21 deg from the 180-view fit) is what makes half B a sound
stand-in for ground truth.

Everything else is held fixed: same RGB, same crops, same split, same encoding.
Only the analyzer count behind the label changes.

Outputs three parallel dataset trees with identical filenames, each directly
consumable by rgb2pol_benchmark/train.py:

    <out>/labels_n{4,8,16,32,90}/{train,val,test}/{RGB,Polarized_encoded}
    <out>/ref_b90/{train,val,test}/{RGB,Polarized_encoded}
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

SPLIT_ROOT = Path("data/processed")
POSE_ROOT = Path("data/raw_original/pose_dataset_run")
DOME_ROOT = Path("data/raw_original/additional_dataset_dome")
OUTDOOR_ROOT = Path("data/raw_original/outdoor_dataset")
SYNTH_ROOT = Path("data/synthetic_angles")
CANONICAL_RAW_ROOT = None
PROVENANCE = {}
CROP = 1250
# All four origins carry a 180-view source. Synthetic renders are especially
# valuable here: being noise-free, their 4-vs-90 label gap isolates pure
# angular undersampling from the measurement noise that confounds real sweeps.
RAW_BACKED = ("pool", "dome", "additional", "synth")
QUADRANTS = {
    "top_left": (0, 0), "top_right": (0, CROP),
    "bottom_left": (CROP, 0), "bottom_right": (CROP, CROP),
}
POOL_QUADRANT_ORDER = ("top_left", "top_right", "bottom_left", "bottom_right")
ANGLE_COUNTS = (4, 8, 16, 32)
CONDITIONS = tuple(f"labels_n{n}" for n in ANGLE_COUNTS) + ("labels_n90", "ref_b90")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=SPLIT_ROOT)
    parser.add_argument("--outdoor-root", type=Path, default=OUTDOOR_ROOT)
    parser.add_argument("--synth-root", type=Path, default=SYNTH_ROOT)
    parser.add_argument("--canonical-raw-root", type=Path)
    parser.add_argument("--provenance", type=Path, default=Path("manifests/sample_provenance.csv"))
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--manifest", type=Path, default=SPLIT_ROOT / "manifest.csv")
    parser.add_argument("--pose-root", type=Path, default=POSE_ROOT)
    parser.add_argument("--dome-root", type=Path, default=DOME_ROOT)
    parser.add_argument(
        "--bayer", default="BG", choices=("RG", "GR", "BG", "GB"),
        help="OpenCV conversion-code prefix; physical RGGB -> COLOR_BayerBG2BGR",
    )
    parser.add_argument(
        "--conditions", default="",
        help="comma-separated subset of CONDITIONS. Restricting to the sparse arms "
             "makes fit_subsets read only the frames those arms need, which is a "
             "large I/O saving when n90/ref_b90 already exist elsewhere.")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_angles(path: Path) -> np.ndarray:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if "corrected_deg" in rows[0]:
        return np.asarray([float(r["corrected_deg"]) for r in rows], dtype=np.float64)
    return np.asarray(
        [float(r["commanded_deg"]) + float(r.get("offset_deg", 0.0)) for r in rows],
        dtype=np.float64,
    )


def angle_subsets(count: int) -> dict[str, np.ndarray]:
    """Disjoint index sets. A=even (train), B=odd (eval); sparse arms from A only.

    Analyzer angle is 180 deg periodic, so an n-angle design places samples at
    k*180/n for k in [0, n) -- the endpoint is EXCLUDED. `np.linspace(0, 89, n)`
    includes both ends and therefore puts the last sample ~2 deg from the first:
    the n=4 arm becomes 3 distinct angles plus a near-duplicate (spacings
    60/58/60/2), which ill-conditions the 3x3 harmonic normal matrix and makes
    the sparse label look worse than a real n-angle capture would be. That would
    inflate the very gap this ablation measures, so select modulo the period.
    """
    even = np.arange(0, count, 2)
    odd = np.arange(1, count, 2)
    subsets = {"labels_n90": even, "ref_b90": odd}
    for n in ANGLE_COUNTS:
        pick = np.round(np.arange(n) * len(even) / n).astype(int) % len(even)
        subsets[f"labels_n{n}"] = even[np.unique(pick)]
    return subsets


def fit_subsets(frames, angles_deg, subsets, bayer):
    """One pass over the sweep; accumulate a separate normal system per subset.

    Reading 180 full-resolution frames dominates the cost, so every subset is
    accumulated from the same decode rather than re-reading per condition.
    """
    code = getattr(cv2, f"COLOR_Bayer{bayer}2BGR")
    theta = np.deg2rad(2.0 * angles_deg)
    basis = np.stack([np.ones_like(theta), np.cos(theta), np.sin(theta)], axis=1)
    member = {k: np.zeros(len(frames), dtype=bool) for k in subsets}
    for key, idx in subsets.items():
        member[key][idx] = True

    rhs = {key: None for key in subsets}
    for position, path in enumerate(frames):
        if not any(member[key][position] for key in subsets):
            continue
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 2:
            raise ValueError(f"expected Bayer mosaic: {path}")
        rgb = cv2.cvtColor(raw, code).astype(np.float32) / 255.0
        for key in subsets:
            if not member[key][position]:
                continue
            if rhs[key] is None:
                rhs[key] = np.zeros(rgb.shape + (3,), dtype=np.float32)
            rhs[key] += rgb[..., None] * basis[position].astype(np.float32)

    out = {}
    for key, idx in subsets.items():
        normal_inv = np.linalg.inv(basis[idx].T @ basis[idx])
        coeffs = rhs[key] @ normal_inv.T.astype(np.float32)
        out[key] = (coeffs[..., 0], coeffs[..., 1], coeffs[..., 2])
    return out


def encode(a: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Green-channel A/C/S -> the shipped encoded PNG (cv2 BGR = sin2, cos2, DoLP)."""
    a_g, c_g, s_g = a[..., 1], c[..., 1], s[..., 1]
    dolp = np.clip(np.sqrt(c_g**2 + s_g**2) / np.maximum(a_g, 1e-8), 0.0, 1.0)
    phi = np.mod(0.5 * np.arctan2(s_g, c_g), np.pi)
    sin2 = (np.sin(2 * phi) + 1.0) * 0.5
    cos2 = (np.cos(2 * phi) + 1.0) * 0.5
    stacked = np.stack([sin2, cos2, dolp], axis=-1)
    return np.rint(np.clip(stacked, 0, 1) * 255.0).astype(np.uint8)


def outdoor_source_id(name: str, cache: dict = {}) -> str:
    """Released crop -> outdoor sweep id, by exact content hash.

    Filenames were rewritten between capture and release, so hashing the encoded
    target against outdoor_dataset/encoded is the only reliable link.
    """
    if Path(name).stem in PROVENANCE:
        return PROVENANCE[Path(name).stem]["raw_capture_id"].split("_")[-1]
    if not cache:
        for path in (OUTDOOR_ROOT / "encoded").glob("*.png"):
            cache[hashlib.sha256(path.read_bytes()).hexdigest()] = path.stem.split("_")[-1]
    for split in ("train", "val", "test"):
        target = SPLIT_ROOT / split / "Polarized_encoded" / name
        if target.is_file():
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest in cache:
                return cache[digest]
    raise FileNotFoundError(f"no outdoor sweep matches {name}")


def capture_for(row, pose_root, dome_root):
    """(source, angles file or None, quadrant or None). None quadrant = already 1250^2."""
    origin = row["origin"]
    if CANONICAL_RAW_ROOT is not None and origin != "synth":
        prov = PROVENANCE[Path(row["dst_name"]).stem]
        collection = {"pool": "run", "dome": "dome", "additional": "outdoor"}[origin]
        capture = CANONICAL_RAW_ROOT / collection / prov["raw_capture_id"]
        angles = capture / "angles.csv"
        return capture / "raw_frames", angles if angles.exists() else None, prov["quadrant"] or None
    if origin == "pool":
        index = int(Path(row["dst_name"]).stem.split("_")[-1])
        capture = pose_root / str((index - 1) // 4 + 2) / "sample_0001" / "ids_rotpol"
        return capture / "raw_frames", capture / "angles.csv", POOL_QUADRANT_ORDER[(index - 1) % 4]
    if origin == "dome":
        capture = dome_root / str(int(row["object_id"].split("_")[-1])) / row["pose_id"]
        return capture / "raw_frames", capture / "angles.csv", row["quadrant"]
    if origin == "additional":
        # Outdoor sweeps are already 1250^2 and ship no angles.csv; angles are
        # nominal frame indices; absolute exposure angles are not independently verified.
        return OUTDOOR_ROOT / "raw" / f"raw_{outdoor_source_id(row['dst_name'])}", None, None
    if origin == "synth":
        return SYNTH_ROOT / f"{Path(row['dst_name']).stem.replace('synth_', '')}.npz", None, None
    raise ValueError(f"{origin} is not raw-backed")


def fit_cube_subsets(path: Path, subsets):
    """Synthetic: one literal intensity cube, no Bayer, no quadrant.

    Solved directly rather than streamed -- the cube is already resident, and
    each subset is a plain column selection out of it.
    """
    payload = np.load(path)
    cube = payload["angles"].astype(np.float32) / 65535.0 * float(payload["scale"])
    angles = np.arange(cube.shape[-1], dtype=np.float64)
    out = {}
    for key, idx in subsets.items():
        theta = np.deg2rad(2.0 * angles[idx])
        basis = np.stack([np.ones_like(theta), np.cos(theta), np.sin(theta)], axis=1)
        coeffs = np.einsum("hwa,ac->hwc", cube[..., idx], basis) @ np.linalg.inv(basis.T @ basis).T
        # Replicate to 3 channels so encode() can take its green index uniformly.
        out[key] = tuple(np.repeat(coeffs[..., i : i + 1], 3, axis=2) for i in range(3))
    return out


def fit_capture_subsets(source: Path, angles_csv, bayer, subsets_for):
    """Dispatch one capture to the right loader and return per-condition A/C/S."""
    if source.suffix == ".npz":
        with np.load(source) as payload:
            count = int(payload["n_angles"])
        return fit_cube_subsets(source, subsets_for(count))
    frames = sorted(source.glob("raw_*.png"))
    if not frames:
        raise FileNotFoundError(f"no raw frames in {source}")
    angles = np.arange(len(frames), dtype=np.float64) if angles_csv is None else read_angles(angles_csv)
    if len(frames) != len(angles):
        raise ValueError(f"{len(frames)} frames vs {len(angles)} angles: {source}")
    return fit_subsets(frames, angles, subsets_for(len(frames)), bayer)


def cut(array, quadrant):
    top, left = QUADRANTS[quadrant]
    return array[top : top + CROP, left : left + CROP]


def main() -> None:
    global SPLIT_ROOT, OUTDOOR_ROOT, SYNTH_ROOT, CANONICAL_RAW_ROOT, PROVENANCE
    args = parse_args()
    SPLIT_ROOT, OUTDOOR_ROOT, SYNTH_ROOT = args.data_root, args.outdoor_root, args.synth_root
    CANONICAL_RAW_ROOT = args.canonical_raw_root
    if args.provenance.exists():
        with args.provenance.open() as handle:
            PROVENANCE = {r["sample_id"]: r for r in csv.DictReader(handle)}
    splits = args.splits.split(",")
    rows = [r for r in csv.DictReader(args.manifest.open()) if r["logical_split"] in splits]
    exportable = [r for r in rows if r["origin"] in RAW_BACKED]

    grouped: dict[tuple, list] = {}
    for row in exportable:
        frames_dir, _, _ = capture_for(row, args.pose_root, args.dome_root)
        grouped.setdefault((str(frames_dir),), []).append(row)
    keys = sorted(grouped)
    if args.num_shards > 1:
        keys = keys[args.shard :: args.num_shards]
    work = [r for key in keys for r in grouped[key]]
    if args.limit:
        work = work[: args.limit]

    conditions = tuple(c for c in args.conditions.split(",") if c) or CONDITIONS
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise SystemExit(f"unknown conditions: {sorted(unknown)}")
    subsets_for = lambda n: {k: v for k, v in angle_subsets(n).items() if k in conditions}

    for condition in conditions:
        for split in splits:
            for sub in ("RGB", "Polarized_encoded"):
                (args.output / condition / split / sub).mkdir(parents=True, exist_ok=True)

    print(f"{len(work)} crops across {len(keys)} captures "
          f"(shard {args.shard + 1}/{args.num_shards})", flush=True)

    cached_key, cached = None, None
    written, skipped = 0, 0
    for position, row in enumerate(work, start=1):
        name, split = row["dst_name"], row["logical_split"]
        targets = {c: args.output / c / split / "Polarized_encoded" / name for c in conditions}
        if all(p.exists() for p in targets.values()) and not args.overwrite:
            skipped += 1
            continue
        frames_dir, angles_csv, quadrant = capture_for(row, args.pose_root, args.dome_root)
        key = (str(frames_dir),)
        if key != cached_key:
            cached = fit_capture_subsets(frames_dir, angles_csv, args.bayer, subsets_for)
            cached_key = key

        for condition in conditions:
            a, c, s = cached[condition]
            take = (lambda x: cut(x, quadrant)) if quadrant else (lambda x: x)
            png = encode(take(a), take(c), take(s))
            cv2.imwrite(str(targets[condition]), png)
            rgb_dst = args.output / condition / split / "RGB" / name
            if not rgb_dst.exists():
                shutil.copy2(SPLIT_ROOT / split / "RGB" / name, rgb_dst)
        written += 1
        if position % 20 == 0 or position == len(work):
            print(f"[{position}/{len(work)}] {name} ({split})", flush=True)

    suffix = "" if args.num_shards == 1 else f"_shard{args.shard}"
    (args.output / f"ablation_summary{suffix}.json").write_text(json.dumps({
        "written": written, "skipped": skipped,
        "splits": splits, "conditions": list(conditions),
        "design": "half A (even angles) trains, half B (odd angles) evaluates; disjoint",
        "sparse_source": "k*180/n for k in [0,n), endpoint excluded (180 deg periodic)",
        "angle_counts": list(ANGLE_COUNTS) + [90],
        "encoding": "cv2 BGR = (sin2phi+1)/2, (cos2phi+1)/2, DoLP",
    }, indent=2))
    print(f"written={written} skipped={skipped}")


if __name__ == "__main__":
    main()
