#!/usr/bin/env python3
"""Fit Stokes and full-resolution residual maps from one retained analyzer stack.

This is an explicit re-analysis export. It never replaces the frozen labels.
Commanded/nominal angles are not claimed to be verified exposure angles.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def design(angles):
    theta = np.deg2rad(np.asarray(angles, dtype=np.float64))
    return np.column_stack([np.ones(len(theta)), np.cos(2 * theta), np.sin(2 * theta)])


def solve_statistics(gram, rhs, sum_squares, count):
    shape = rhs.shape
    beta = np.linalg.solve(gram, rhs.reshape(3, -1)).reshape(shape)
    fitted_energy = np.einsum("i...,ij,j...->...", beta, gram, beta)
    cross = np.sum(beta * rhs, axis=0)
    sse = np.maximum(sum_squares - 2 * cross + fitted_energy, 0)
    return beta, np.sqrt(sse / count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    angles_group = parser.add_mutually_exclusive_group(required=True)
    angles_group.add_argument("--angles-csv", type=Path)
    angles_group.add_argument("--nominal-index-angles", action="store_true",
                              help="Explicitly use 0..179 deg when angle metadata is absent")
    sensor = parser.add_mutually_exclusive_group()
    sensor.add_argument("--bayer", choices=["BG", "GB", "RG", "GR"],
                        help="OpenCV Bayer conversion prefix; the historical physical RGGB uses BG")
    sensor.add_argument("--grayscale", action="store_true")
    args = parser.parse_args()
    import cv2

    if args.output.exists():
        parser.error("Output must be a new directory; frozen labels are never overwritten")
    # Raw captures name frames raw_000.png; the released sweep archives use 000.png.
    paths = sorted(args.raw_dir.glob("raw_*.png")) or sorted(args.raw_dir.glob("[0-9][0-9][0-9].png"))
    if [int(p.stem.rsplit("_", 1)[-1]) for p in paths] != list(range(180)):
        parser.error("Expected 180 frames named raw_000.png ... raw_179.png or 000.png ... 179.png")
    if args.angles_csv:
        with args.angles_csv.open(newline="") as handle:
            rows = sorted(csv.DictReader(handle), key=lambda r: int(r["index"]))
        if [int(r["index"]) for r in rows] != list(range(180)):
            parser.error("Angle CSV must cover every frame index exactly once")
        angles = [float(r.get("corrected_deg") or r["commanded_deg"]) for r in rows]
    else:
        angles = list(range(180))
    basis = design(angles)
    gram = basis.T @ basis
    rhs = sum_squares = maximum = None
    for index, path in enumerate(paths):
        frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if frame is None or frame.dtype not in [np.uint8, np.uint16]:
            raise ValueError(f"Unsupported raw frame: {path}")
        scale = float(np.iinfo(frame.dtype).max)
        if frame.ndim == 2:
            if args.bayer:
                code = getattr(cv2, f"COLOR_Bayer{args.bayer}2BGR")
                frame = cv2.cvtColor(cv2.cvtColor(frame, code), cv2.COLOR_BGR2RGB)
            elif args.grayscale:
                frame = np.repeat(frame[..., None], 3, axis=2)
            else:
                parser.error("Single-channel frames require an explicit --bayer or --grayscale convention")
        elif frame.ndim == 3 and frame.shape[-1] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(f"Unsupported raw shape: {path}")
        intensity = frame.astype(np.float64) / scale
        if rhs is None:
            rhs = np.zeros((3, *intensity.shape), dtype=np.float64)
            sum_squares = np.zeros_like(intensity)
            maximum = np.zeros_like(intensity)
        if intensity.shape != sum_squares.shape:
            raise ValueError("Frame shape changed within the sweep")
        rhs += basis[index, :, None, None, None] * intensity[None]
        sum_squares += intensity * intensity
        np.maximum(maximum, intensity, out=maximum)
        if (index + 1) % 30 == 0:
            print(f"Accumulated {index + 1}/180 frames", flush=True)
    beta, residual = solve_statistics(gram, rhs, sum_squares, 180)
    s0, s1, s2 = 2 * beta
    magnitude = np.hypot(s1, s2)
    dolp = np.clip(magnitude / np.maximum(s0, 1e-12), 0, 1)
    aolp = np.mod(0.5 * np.arctan2(s2, s1), np.pi)
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "stokes_and_residuals.npz",
                        s0=s0.astype(np.float32), s1=s1.astype(np.float32),
                        s2=s2.astype(np.float32), residual_rmse=residual.astype(np.float32),
                        residual_nrmse=(residual / np.maximum(beta[0], 1e-12)).astype(np.float32),
                        maximum_intensity=maximum.astype(np.float32))
    green_angle = aolp[..., 1]
    encoded = np.stack([dolp[..., 1], (np.cos(2 * green_angle) + 1) / 2,
                        (np.sin(2 * green_angle) + 1) / 2], axis=-1)
    encoded = np.rint(encoded * 255).astype(np.uint8)
    if not cv2.imwrite(str(args.output / "polarization_encoded.png"), cv2.cvtColor(encoded, cv2.COLOR_RGB2BGR)):
        raise OSError("Failed to write encoded polarization")
    metadata = {"frames": 180, "residual_degrees_of_freedom": 177,
                "channel_order": "RGB", "stokes_units": "normalized analyzer intensity",
                "residual_rmse_denominator": 180,
                "angle_provenance": "provided commanded/corrected CSV" if args.angles_csv else "nominal frame index; no angle log",
                "exposure_angle_verified": False, "bayer_conversion_prefix": args.bayer,
                "scalar_encoding_channel": "green", "aolp_units": "radians modulo pi",
                "reference_status": "measurement-derived fit; not independent absolute ground truth",
                "frozen_labels_modified": False}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote Stokes, residual maps, and green-channel encoding to {args.output}")


if __name__ == "__main__":
    main()
