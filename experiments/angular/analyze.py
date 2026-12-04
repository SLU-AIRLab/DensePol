#!/usr/bin/env python3
"""Angle-count convergence analysis for DensePol.

This script intentionally does *not* treat the 180-angle estimate as absolute
ground truth.  It reports three complementary quantities:

1. convergence/deviation to the 180-view within-stack reference;
2. agreement between two disjoint, equal-budget angle subsets; and
3. prediction error on angular measurements not used by the sparse fit.

The raw 2500 x 2500 sensor pixels are fit directly, matching the construction of
the released 1250 x 1250 quadrant targets.  The four quadrants are never treated
as independent observations; one output file corresponds to one full capture.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


RUN_ROOT_DEFAULT = Path("data/raw/run")
DOME_ROOT_DEFAULT = Path("data/raw/dome")
OUT_ROOT_DEFAULT = Path("outputs/angular")

ANGLE_COUNTS = (4, 8, 16, 32, 90)
DISJOINT_SHIFTS = {4: 22, 8: 11, 16: 6, 32: 3, 90: 1}
AOLP_THRESHOLDS = (0.02, 0.05, 0.10)
N_TOTAL = 180


@dataclass(frozen=True)
class Capture:
    capture_id: str
    source: str
    group_id: str
    raw_dir: Path
    angles_csv: Path


def numeric_key(text: str) -> tuple[int, str]:
    try:
        return int(text), text
    except ValueError:
        return 10**12, text


def discover_captures(
    run_root: Path,
    dome_root: Path,
    source: str,
) -> list[Capture]:
    captures: list[Capture] = []

    if source in {"run", "both"}:
        for run_dir in sorted(run_root.iterdir(), key=lambda p: numeric_key(p.name)):
            if not run_dir.is_dir() or run_dir.name == "0_LOL":
                continue
            canonical = run_dir.name.startswith("run_")
            if not canonical and not run_dir.name.isdigit():
                continue
            number = int(run_dir.name.split("_")[-1])
            base = run_dir if canonical else run_dir / "sample_0001" / "ids_rotpol"
            raw_dir = base / "raw_frames"
            angles_csv = base / "angles.csv"
            if len(list(raw_dir.glob("raw_*.png"))) != N_TOTAL or not angles_csv.exists():
                continue
            captures.append(
                Capture(
                    capture_id=f"run_{number}",
                    source="run",
                    group_id=f"run_{number}",
                    raw_dir=raw_dir,
                    angles_csv=angles_csv,
                )
            )

    if source in {"dome", "both"}:
        for pose_dir in sorted(dome_root.glob("dome_obj_*_pose_*")):
            parts = pose_dir.name.split("_")
            number, pose = int(parts[2]), f"pose_{parts[4]}"
            raw_dir, angles_csv = pose_dir / "raw_frames", pose_dir / "angles.csv"
            if len(list(raw_dir.glob("raw_*.png"))) == N_TOTAL and angles_csv.exists():
                captures.append(Capture(
                    capture_id=f"dome_obj{number}_{pose}", source="dome",
                    group_id=f"dome_obj{number}", raw_dir=raw_dir, angles_csv=angles_csv,
                ))
        for object_dir in sorted(dome_root.iterdir(), key=lambda p: numeric_key(p.name)):
            if not object_dir.is_dir() or object_dir.name.startswith("dome_obj_"):
                continue
            for pose_dir in sorted(object_dir.iterdir(), key=lambda p: p.name):
                if not pose_dir.is_dir():
                    continue
                raw_dir = pose_dir / "raw_frames"
                angles_csv = pose_dir / "angles.csv"
                if len(list(raw_dir.glob("raw_*.png"))) != N_TOTAL or not angles_csv.exists():
                    continue
                captures.append(
                    Capture(
                        capture_id=f"dome_obj{object_dir.name}_{pose_dir.name}",
                        source="dome",
                        # Poses of the same physical object are a bootstrap cluster.
                        group_id=f"dome_obj{object_dir.name}",
                        raw_dir=raw_dir,
                        angles_csv=angles_csv,
                    )
                )

    captures.sort(key=lambda c: (c.source, c.capture_id))
    return captures


def read_angles(path: Path) -> np.ndarray:
    by_index: dict[int, float] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            index = int(row["index"])
            value = row.get("corrected_deg") or row.get("commanded_deg") or row["index"]
            by_index[index] = float(value)
    if set(by_index) != set(range(N_TOTAL)):
        missing = sorted(set(range(N_TOTAL)) - set(by_index))
        raise ValueError(f"{path}: expected indices 0..179; missing={missing[:10]}")
    return np.asarray([by_index[index] for index in range(N_TOTAL)], dtype=np.float64)


def frame_index(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def frame_paths(raw_dir: Path) -> list[Path]:
    paths = sorted(raw_dir.glob("raw_*.png"), key=frame_index)
    indices = [frame_index(path) for path in paths]
    if indices != list(range(N_TOTAL)):
        raise ValueError(f"{raw_dir}: expected raw_000.png ... raw_179.png")
    return paths


def deterministic_even_offset(key: str, stride: int) -> tuple[int, int]:
    if stride <= 2:
        return 0, 0
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    choices = np.arange(0, stride - 1, 2, dtype=np.int64)
    return int(choices[digest[0] % len(choices)]), int(choices[digest[1] % len(choices)])


def sample_coordinates(
    height: int,
    width: int,
    stride: int,
    capture_id: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return a deterministic spatial lattice spanning all four pixel parities."""

    if stride < 2:
        yy, xx = np.indices((height, width), dtype=np.int32)
        return yy.ravel(), xx.ravel(), {"offset_y": 0, "offset_x": 0}

    offset_y, offset_x = deterministic_even_offset(capture_id, stride)
    all_y: list[np.ndarray] = []
    all_x: list[np.ndarray] = []
    for dy in (0, 1):
        for dx in (0, 1):
            ys = np.arange(offset_y + dy, height, stride, dtype=np.int32)
            xs = np.arange(offset_x + dx, width, stride, dtype=np.int32)
            yy, xx = np.meshgrid(ys, xs, indexing="ij")
            all_y.append(yy.ravel())
            all_x.append(xx.ravel())
    return (
        np.concatenate(all_y),
        np.concatenate(all_x),
        {"offset_y": offset_y, "offset_x": offset_x},
    )


def load_sampled_stack(
    capture: Capture,
    spatial_stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    paths = frame_paths(capture.raw_dir)
    with Image.open(paths[0]) as image:
        first = np.asarray(image)
    if first.ndim != 2:
        raise ValueError(f"{paths[0]}: expected a single-channel raw image")
    height, width = first.shape
    coord_y, coord_x, sample_meta = sample_coordinates(
        height, width, spatial_stride, capture.capture_id
    )
    values = np.empty((N_TOTAL, coord_y.size), dtype=np.float32)
    values[0] = first[coord_y, coord_x]

    for index, path in enumerate(paths[1:], start=1):
        with Image.open(path) as image:
            frame = np.asarray(image)
        if frame.shape != (height, width):
            raise ValueError(f"{path}: shape {frame.shape}, expected {(height, width)}")
        values[index] = frame[coord_y, coord_x]

    sample_meta.update(
        {
            "raw_height": height,
            "raw_width": width,
            "sampled_pixels": int(coord_y.size),
            "spatial_stride": spatial_stride,
        }
    )
    return values, coord_y, coord_x, sample_meta


def design_matrix(angles_deg: np.ndarray) -> np.ndarray:
    theta = np.deg2rad(angles_deg)
    return np.column_stack(
        [np.ones(theta.size), np.cos(2.0 * theta), np.sin(2.0 * theta)]
    ).astype(np.float64)


def fit_ols(design: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gram = design.T @ design
    rhs = design.T @ values
    beta = np.linalg.solve(gram, rhs)
    return beta, rhs


def polarization_from_beta(beta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean_intensity = beta[0]
    denominator = np.where(np.abs(mean_intensity) > 1e-12, mean_intensity, np.nan)
    q = beta[1] / denominator
    u = beta[2] / denominator
    dolp = np.hypot(q, u)
    aolp = 0.5 * np.arctan2(u, q)
    return mean_intensity, q, u, dolp, aolp


def circular_aolp_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = a - b
    return 0.5 * np.abs(np.arctan2(np.sin(2.0 * delta), np.cos(2.0 * delta)))


def finite_values(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    selected = values[mask]
    return selected[np.isfinite(selected)]


def distribution_stats(values: np.ndarray, mask: np.ndarray, prefix: str) -> dict[str, float]:
    selected = finite_values(values, mask)
    if selected.size == 0:
        return {
            f"{prefix}_mean": math.nan,
            f"{prefix}_median": math.nan,
            f"{prefix}_p95": math.nan,
        }
    return {
        f"{prefix}_mean": float(np.mean(selected)),
        f"{prefix}_median": float(np.median(selected)),
        f"{prefix}_p95": float(np.percentile(selected, 95.0)),
    }


def compare_estimates(
    beta_a: np.ndarray,
    beta_b: np.ndarray,
    valid_mask: np.ndarray,
    reference_dolp: np.ndarray,
    prefix: str,
) -> dict[str, float]:
    _, q_a, u_a, dolp_a, aolp_a = polarization_from_beta(beta_a)
    _, q_b, u_b, dolp_b, aolp_b = polarization_from_beta(beta_b)

    qu_l2 = np.hypot(q_a - q_b, u_a - u_b)
    dolp_abs = np.abs(dolp_a - dolp_b)
    aolp_deg = np.rad2deg(circular_aolp_difference(aolp_a, aolp_b))

    result: dict[str, float] = {}
    result.update(distribution_stats(qu_l2, valid_mask, f"{prefix}_qu_l2"))
    result.update(distribution_stats(dolp_abs, valid_mask, f"{prefix}_dolp_mae"))

    primary_aolp_mask = valid_mask & (reference_dolp > 0.05)
    result.update(
        distribution_stats(aolp_deg, primary_aolp_mask, f"{prefix}_aolp_mae_deg")
    )
    for threshold in AOLP_THRESHOLDS:
        mask = valid_mask & (reference_dolp > threshold)
        selected = finite_values(aolp_deg, mask)
        key = f"{prefix}_aolp_mean_dolp{int(round(threshold * 100)):02d}"
        result[key] = float(np.mean(selected)) if selected.size else math.nan

    weights = np.where(primary_aolp_mask, reference_dolp, 0.0)
    finite = np.isfinite(aolp_deg) & np.isfinite(weights)
    weight_sum = float(np.sum(weights[finite]))
    result[f"{prefix}_aolp_weighted_mean_deg"] = (
        float(np.sum(aolp_deg[finite] * weights[finite]) / weight_sum)
        if weight_sum > 0.0
        else math.nan
    )
    result[f"{prefix}_dolp_gt1_fraction"] = float(
        np.mean((dolp_a[valid_mask] > 1.0))
    )
    return result


def balanced_base_indices(n_angles: int) -> np.ndarray:
    indices = np.floor(np.arange(n_angles, dtype=np.float64) * N_TOTAL / n_angles).astype(
        np.int64
    )
    if np.unique(indices).size != n_angles:
        raise AssertionError(f"N={n_angles}: balanced selection contains duplicates")
    return indices


def unique_rotations(n_angles: int) -> list[tuple[int, np.ndarray]]:
    base = balanced_base_indices(n_angles)
    seen: set[tuple[int, ...]] = set()
    rotations: list[tuple[int, np.ndarray]] = []
    for offset in range(N_TOTAL):
        indices = np.sort((base + offset) % N_TOTAL)
        key = tuple(int(value) for value in indices)
        if key in seen:
            continue
        seen.add(key)
        rotations.append((offset, indices))
    return rotations


def limit_rotations(
    rotations: list[tuple[int, np.ndarray]],
    max_phases: int,
) -> list[tuple[int, np.ndarray]]:
    if max_phases <= 0 or max_phases >= len(rotations):
        return rotations
    positions = np.floor(
        np.arange(max_phases, dtype=np.float64) * len(rotations) / max_phases
    ).astype(int)
    return [rotations[int(position)] for position in np.unique(positions)]


def heldout_prediction_stats(
    beta: np.ndarray,
    train_indices: np.ndarray,
    train_rhs: np.ndarray,
    train_values: np.ndarray,
    full_gram: np.ndarray,
    full_rhs: np.ndarray,
    full_y2: np.ndarray,
    reference_mean: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float]:
    # SSE over all angles, computed from sufficient statistics.
    sse_all = (
        full_y2
        - 2.0 * np.sum(beta * full_rhs, axis=0)
        + np.sum(beta * (full_gram @ beta), axis=0)
    )

    train_y2 = np.sum(np.square(train_values, dtype=np.float64), axis=0)
    # For an OLS solution, beta^T X^T y == beta^T X^T X beta.
    sse_train = train_y2 - np.sum(beta * train_rhs, axis=0)
    sse_heldout = np.maximum(sse_all - sse_train, 0.0)
    n_heldout = N_TOTAL - int(train_indices.size)
    rmse_dn = np.sqrt(sse_heldout / n_heldout)
    nrmse = rmse_dn / np.maximum(np.abs(reference_mean), 1e-6)

    result: dict[str, float] = {}
    result.update(distribution_stats(rmse_dn, valid_mask, "heldout_rmse_dn"))
    result.update(distribution_stats(nrmse, valid_mask, "heldout_nrmse"))
    return result


def dense_diagnostics(
    values: np.ndarray,
    design: np.ndarray,
    beta_reference: np.ndarray,
    reference_mean: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    full_gram_inv = np.linalg.inv(design.T @ design)
    prediction = design @ beta_reference
    residual = values - prediction

    leverage = np.einsum("ij,jk,ik->i", design, full_gram_inv, design)
    press_residual = residual / (1.0 - leverage[:, None])
    loo_rmse_dn = np.sqrt(np.mean(np.square(press_residual), axis=0))
    loo_nrmse = loo_rmse_dn / np.maximum(np.abs(reference_mean), 1e-6)

    residual_rmse_dn = np.sqrt(np.mean(np.square(residual), axis=0))
    residual_nrmse = residual_rmse_dn / np.maximum(np.abs(reference_mean), 1e-6)

    centered = values - reference_mean[None, :]
    residual_energy = np.sum(np.square(residual, dtype=np.float64), axis=0)
    centered_energy = np.sum(np.square(centered, dtype=np.float64), axis=0)
    residual_energy_fraction = residual_energy / np.maximum(centered_energy, 1e-12)

    diagnostics: dict[str, float] = {}
    diagnostics.update(distribution_stats(loo_rmse_dn, valid_mask, "loo179_rmse_dn"))
    diagnostics.update(distribution_stats(loo_nrmse, valid_mask, "loo179_nrmse"))
    diagnostics.update(
        distribution_stats(residual_rmse_dn, valid_mask, "fullfit_residual_rmse_dn")
    )
    diagnostics.update(
        distribution_stats(residual_nrmse, valid_mask, "fullfit_residual_nrmse")
    )
    diagnostics.update(
        distribution_stats(
            residual_energy_fraction,
            valid_mask,
            "fullfit_residual_energy_fraction",
        )
    )
    return diagnostics, residual


def spectrum_stats(values: np.ndarray, valid_mask: np.ndarray) -> list[dict[str, float]]:
    selected = values[:, valid_mask]
    if selected.shape[1] == 0:
        return []
    coefficients = np.fft.rfft(selected, axis=0)
    power = np.mean(np.square(np.abs(coefficients)), axis=1)
    reference_power = max(float(power[1]), 1e-12)
    total_non_dc = max(float(np.sum(power[1:])), 1e-12)
    rows = []
    for frequency, value in enumerate(power):
        rows.append(
            {
                "frequency_index": frequency,
                "mean_power": float(value),
                "power_relative_to_physical_harmonic": float(value / reference_power),
                "fraction_non_dc_power": float(value / total_non_dc) if frequency > 0 else math.nan,
            }
        )
    return rows


def write_csv_atomic(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def analyze_capture(
    capture: Capture,
    out_root: Path,
    spatial_stride: int,
    min_mean_dn: float,
    saturation_dn: float,
    max_phases: int,
    compute_spectrum: bool,
) -> None:
    start_time = time.time()
    values, _, _, sample_meta = load_sampled_stack(capture, spatial_stride)
    angles_deg = read_angles(capture.angles_csv)
    design = design_matrix(angles_deg)

    beta_reference, full_rhs = fit_ols(design, values)
    full_gram = design.T @ design
    full_y2 = np.sum(np.square(values, dtype=np.float64), axis=0)
    reference_mean, _, _, reference_dolp, _ = polarization_from_beta(beta_reference)

    saturated = np.max(values, axis=0) >= saturation_dn
    low_signal = reference_mean < min_mean_dn
    finite_reference = np.all(np.isfinite(beta_reference), axis=0)
    valid_mask = (~saturated) & (~low_signal) & finite_reference
    primary_aolp_mask = valid_mask & (reference_dolp > 0.05)

    diagnostics, _ = dense_diagnostics(
        values,
        design,
        beta_reference,
        reference_mean,
        valid_mask,
    )
    diagnostics.update(
        {
            "capture_id": capture.capture_id,
            "source": capture.source,
            "group_id": capture.group_id,
            "valid_pixels": int(np.sum(valid_mask)),
            "aolp_pixels_dolp05": int(np.sum(primary_aolp_mask)),
            "sampled_pixels": int(values.shape[1]),
            "valid_fraction": float(np.mean(valid_mask)),
            "saturated_fraction": float(np.mean(saturated)),
            "low_signal_fraction": float(np.mean(low_signal)),
            "reference_dolp_gt1_fraction_valid": float(
                np.mean(reference_dolp[valid_mask] > 1.0) if np.any(valid_mask) else math.nan
            ),
            "min_mean_dn": min_mean_dn,
            "saturation_dn": saturation_dn,
            **sample_meta,
        }
    )

    common = {
        "capture_id": capture.capture_id,
        "source": capture.source,
        "group_id": capture.group_id,
        "sampled_pixels": int(values.shape[1]),
        "valid_pixels": int(np.sum(valid_mask)),
        "aolp_pixels_dolp05": int(np.sum(primary_aolp_mask)),
        "spatial_stride": spatial_stride,
    }
    phase_rows: list[dict[str, object]] = []

    for n_angles in ANGLE_COUNTS:
        rotations = limit_rotations(unique_rotations(n_angles), max_phases)
        shift = DISJOINT_SHIFTS[n_angles]
        for phase_index, (phase_offset, indices_a) in enumerate(rotations):
            indices_b = np.sort((indices_a + shift) % N_TOTAL)
            overlap = np.intersect1d(indices_a, indices_b)
            if overlap.size:
                raise AssertionError(
                    f"N={n_angles}, phase={phase_offset}: disjoint sets overlap at {overlap}"
                )

            design_a = design[indices_a]
            values_a = values[indices_a]
            beta_a, rhs_a = fit_ols(design_a, values_a)

            design_b = design[indices_b]
            values_b = values[indices_b]
            beta_b, _ = fit_ols(design_b, values_b)

            row: dict[str, object] = {
                **common,
                "n_angles": n_angles,
                "phase_index": phase_index,
                "phase_offset_deg": phase_offset,
                "n_unique_phases": len(rotations),
                "disjoint_shift_deg": shift,
                "selected_indices": " ".join(str(int(value)) for value in indices_a),
                "is_reference": 0,
            }
            row.update(
                compare_estimates(
                    beta_a,
                    beta_reference,
                    valid_mask,
                    reference_dolp,
                    "conv",
                )
            )
            row.update(
                compare_estimates(
                    beta_a,
                    beta_b,
                    valid_mask,
                    reference_dolp,
                    "disjoint",
                )
            )
            row.update(
                heldout_prediction_stats(
                    beta_a,
                    indices_a,
                    rhs_a,
                    values_a,
                    full_gram,
                    full_rhs,
                    full_y2,
                    reference_mean,
                    valid_mask,
                )
            )
            phase_rows.append(row)

    # The 180-view point is a self-reference and is zero by definition.  It is
    # included only so downstream plotting can show the endpoint explicitly.
    reference_row: dict[str, object] = {
        **common,
        "n_angles": 180,
        "phase_index": 0,
        "phase_offset_deg": 0,
        "n_unique_phases": 1,
        "disjoint_shift_deg": "",
        "selected_indices": "0..179",
        "is_reference": 1,
    }
    reference_row.update(
        compare_estimates(
            beta_reference,
            beta_reference,
            valid_mask,
            reference_dolp,
            "conv",
        )
    )
    phase_rows.append(reference_row)

    phase_path = out_root / "per_capture" / f"{capture.capture_id}.csv"
    diagnostics_path = out_root / "diagnostics" / f"{capture.capture_id}.json"
    write_csv_atomic(phase_path, phase_rows)

    diagnostics["elapsed_seconds"] = time.time() - start_time
    diagnostics["phase_rows"] = len(phase_rows)
    write_json_atomic(diagnostics_path, diagnostics)

    if compute_spectrum:
        rows = spectrum_stats(values, valid_mask)
        for row in rows:
            row.update(
                {
                    "capture_id": capture.capture_id,
                    "source": capture.source,
                    "group_id": capture.group_id,
                    "valid_pixels": int(np.sum(valid_mask)),
                }
            )
        if rows:
            write_csv_atomic(out_root / "spectra" / f"{capture.capture_id}.csv", rows)

    print(
        f"[{capture.capture_id}] pixels={values.shape[1]} valid={np.mean(valid_mask):.3f} "
        f"rows={len(phase_rows)} elapsed={time.time() - start_time:.1f}s",
        flush=True,
    )


def parse_capture_ids(text: str) -> set[str]:
    return {item.strip() for item in text.split(",") if item.strip()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT_DEFAULT)
    parser.add_argument("--dome-root", type=Path, default=DOME_ROOT_DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT_ROOT_DEFAULT)
    parser.add_argument("--source", choices=("run", "dome", "both"), default="both")
    parser.add_argument(
        "--capture-ids",
        default="",
        help="Comma-separated IDs such as run_10,dome_obj1_pose_04",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument(
        "--spatial-stride",
        type=int,
        default=32,
        help="Sampling stride on the 2500^2 raw image; all four pixel parities are retained",
    )
    parser.add_argument("--min-mean-dn", type=float, default=5.0)
    parser.add_argument("--saturation-dn", type=float, default=250.0)
    parser.add_argument(
        "--max-phases",
        type=int,
        default=0,
        help="0 uses all unique phase rotations; positive values select an even subset",
    )
    parser.add_argument("--no-spectrum", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.nshards <= 0 or not 0 <= args.shard < args.nshards:
        raise ValueError(f"Require 0 <= shard < nshards, got {args.shard}/{args.nshards}")
    if args.spatial_stride <= 0:
        raise ValueError("--spatial-stride must be positive")

    captures = discover_captures(args.run_root, args.dome_root, args.source)
    requested = parse_capture_ids(args.capture_ids)
    if requested:
        captures = [capture for capture in captures if capture.capture_id in requested]
        found = {capture.capture_id for capture in captures}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"Requested captures were not found: {missing}")
    if args.limit > 0:
        captures = captures[: args.limit]
    captures = captures[args.shard :: args.nshards]

    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "run_root": str(args.run_root),
        "dome_root": str(args.dome_root),
        "out": str(args.out),
        "source": args.source,
        "capture_ids": sorted(requested),
        "limit": args.limit,
        "shard": args.shard,
        "nshards": args.nshards,
        "spatial_stride": args.spatial_stride,
        "min_mean_dn": args.min_mean_dn,
        "saturation_dn": args.saturation_dn,
        "max_phases": args.max_phases,
        "compute_spectrum": not args.no_spectrum,
        "angle_counts": list(ANGLE_COUNTS) + [180],
        "captures_selected": len(captures),
        "claim_scope": (
            "Internal convergence/model consistency only; no absolute ground-truth claim."
        ),
    }
    write_json_atomic(args.out / f"config_shard_{args.shard:03d}.json", config)

    print(
        f"Discovered/selected {len(captures)} captures for shard "
        f"{args.shard}/{args.nshards}; output={args.out}",
        flush=True,
    )
    failures = 0
    for position, capture in enumerate(captures, start=1):
        phase_path = args.out / "per_capture" / f"{capture.capture_id}.csv"
        diagnostics_path = args.out / "diagnostics" / f"{capture.capture_id}.json"
        if phase_path.exists() and diagnostics_path.exists() and not args.overwrite:
            print(
                f"[{position}/{len(captures)}] skip complete {capture.capture_id}",
                flush=True,
            )
            continue
        print(f"[{position}/{len(captures)}] analyze {capture.capture_id}", flush=True)
        try:
            analyze_capture(
                capture=capture,
                out_root=args.out,
                spatial_stride=args.spatial_stride,
                min_mean_dn=args.min_mean_dn,
                saturation_dn=args.saturation_dn,
                max_phases=args.max_phases,
                compute_spectrum=not args.no_spectrum,
            )
        except Exception:
            failures += 1
            error_path = args.out / "errors" / f"{capture.capture_id}.txt"
            error_path.parent.mkdir(parents=True, exist_ok=True)
            error_path.write_text(traceback.format_exc())
            print(f"FAILED {capture.capture_id}; see {error_path}", flush=True)

    if failures:
        raise SystemExit(f"Completed with {failures} failed capture(s)")


if __name__ == "__main__":
    main()
