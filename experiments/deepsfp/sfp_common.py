"""Shared polarization I/O, physics, and metrics for the DeepSfP benchmark.

The generator/downstream boundary is normalized linear Stokes:

    q = S1 / S0 = DoLP * cos(2 * AoLP)
    u = S2 / S0 = DoLP * sin(2 * AoLP)

Every generator is decoded into q/u before resizing, blending, analyzer
synthesis, or normal-prior construction.  This avoids interpolating a wrapped
angle and makes the downstream benchmark independent of generator code.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import scipy.io as sio


DEFAULT_DATA_ROOT = Path("data/DeepSfPData")
OFFICIAL_SIDE = 1024


def read_split(data_root: os.PathLike | str, split: str) -> List[str]:
    """Read official relative MAT paths, preserving lighting-condition names."""
    path = Path(data_root) / "SurfaceNormals" / f"{split}_list.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        rows = [row[0].strip() for row in csv.reader(handle) if row and row[0].strip()]
    return [row for row in rows if row.lower() not in {"name", "filename"}]


def sample_id(relative_mat: str) -> str:
    """Return a flat, collision-free ID such as ``indoor__box_f``."""
    stem = Path(relative_mat).with_suffix("").as_posix()
    return stem.replace("/", "__")


def mat_path(data_root: os.PathLike | str, relative_mat: str) -> Path:
    return Path(data_root) / "SurfaceNormals" / "objects" / relative_mat


def center_square(array: np.ndarray, side: int = OFFICIAL_SIDE) -> np.ndarray:
    """Apply the official central 1024 crop (columns 100:1124 for raw data)."""
    height, width = array.shape[:2]
    if height < side or width < side:
        raise ValueError(f"Cannot crop {array.shape} to {side}x{side}")
    top = (height - side) // 2
    left = (width - side) // 2
    return np.ascontiguousarray(array[top : top + side, left : left + side, ...])


def load_mat_sample(
    data_root: os.PathLike | str,
    relative_mat: str,
    *,
    crop: bool = True,
) -> Dict[str, np.ndarray]:
    """Load one official DeepSfP sample and normalize its ground-truth normals."""
    path = mat_path(data_root, relative_mat)
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = sio.loadmat(path, variable_names=["images", "mask", "normals_gt"])
    missing = {"images", "mask", "normals_gt"} - set(raw)
    if missing:
        raise KeyError(f"{path}: missing {sorted(missing)}")
    result = {
        "images": raw["images"].astype(np.float32),
        "mask": raw["mask"].astype(bool),
        "normals_gt": raw["normals_gt"].astype(np.float32),
    }
    if crop:
        result = {key: center_square(value) for key, value in result.items()}
    normals = result["normals_gt"]
    result["normals_gt"] = normals / np.maximum(
        np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8
    )
    return result


def project_qu(q: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Replace non-finite values and radially project q/u onto the unit disk."""
    q = np.nan_to_num(np.asarray(q, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    u = np.nan_to_num(np.asarray(u, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    magnitude = np.sqrt(q * q + u * u)
    scale = np.maximum(magnitude, 1.0)
    return q / scale, u / scale


def stokes_from_analyzers(images: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert [I0,I45,I90,I135] into unpolarized intensity, q, and u."""
    if images.ndim != 3 or images.shape[-1] != 4:
        raise ValueError(f"Expected HxWx4 analyzer stack, got {images.shape}")
    images = np.asarray(images, dtype=np.float32)
    i0, i45, i90, i135 = (images[..., index] for index in range(4))
    s0 = 0.5 * (i0 + i45 + i90 + i135)
    i_un = 0.5 * s0
    q = (i0 - i90) / np.maximum(s0, 1e-8)
    u = (i45 - i135) / np.maximum(s0, 1e-8)
    q, u = project_qu(q, u)
    return i_un, q, u


def analyzers_from_stokes(i_un: np.ndarray, q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Synthesize analyzer images at 0/45/90/135 degrees from I_un and q/u."""
    i_un = np.asarray(i_un, dtype=np.float32)
    q, u = project_qu(q, u)
    if i_un.shape != q.shape or q.shape != u.shape:
        raise ValueError(f"Shape mismatch: I_un={i_un.shape}, q={q.shape}, u={u.shape}")
    return np.stack(
        [
            i_un * (1.0 + q),
            i_un * (1.0 + u),
            i_un * (1.0 - q),
            i_un * (1.0 - u),
        ],
        axis=-1,
    ).astype(np.float32)


def dolp_aolp(q: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    q, u = project_qu(q, u)
    return np.sqrt(q * q + u * u), 0.5 * np.arctan2(u, q)


def diffuse_dolp(theta: np.ndarray, refractive_index: float = 1.5) -> np.ndarray:
    n = refractive_index
    sin2 = np.sin(theta) ** 2
    cos = np.cos(theta)
    numerator = (n - 1.0 / n) ** 2 * sin2
    denominator = (
        2
        + 2 * n**2
        - (n + 1.0 / n) ** 2 * sin2
        + 4 * cos * np.sqrt(np.maximum(n**2 - sin2, 0.0))
    )
    return numerator / np.maximum(denominator, 1e-8)


def specular_dolp(theta: np.ndarray, refractive_index: float = 1.5) -> np.ndarray:
    n = refractive_index
    sin2 = np.sin(theta) ** 2
    cos = np.cos(theta)
    numerator = 2 * sin2 * cos * np.sqrt(np.maximum(n**2 - sin2, 0.0))
    denominator = n**2 - sin2 - n**2 * sin2 + 2 * sin2**2
    return numerator / np.maximum(denominator, 1e-8)


def _normal_from_angles(theta: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    normal = np.stack(
        [
            np.cos(azimuth) * np.sin(theta),
            np.sin(azimuth) * np.sin(theta),
            np.cos(theta),
        ],
        axis=-1,
    )
    return (normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)).astype(
        np.float32
    )


def analytic_normal_priors(
    q: np.ndarray,
    u: np.ndarray,
    refractive_index: float = 1.5,
    lookup_size: int = 4096,
) -> np.ndarray:
    """Return official-style diffuse/specular normal candidates as HxWx9."""
    rho, phi = dolp_aolp(q, u)
    theta_grid = np.linspace(0.0, np.pi / 2.0, lookup_size, dtype=np.float64)

    rho_diff = diffuse_dolp(theta_grid, refractive_index)
    theta_diff = np.interp(
        np.clip(rho, 0.0, float(rho_diff.max())), rho_diff, theta_grid
    )

    brewster = math.atan(refractive_index)
    theta_near_grid = np.linspace(0.0, brewster, lookup_size, dtype=np.float64)
    rho_near = specular_dolp(theta_near_grid, refractive_index)
    theta_far_grid = np.linspace(brewster, np.pi / 2.0, lookup_size, dtype=np.float64)
    rho_far = specular_dolp(theta_far_grid, refractive_index)
    rho_spec = np.clip(rho, 0.0, float(rho_near.max()))
    theta_near = np.interp(rho_spec, rho_near, theta_near_grid)
    theta_far = np.interp(rho_spec, rho_far[::-1], theta_far_grid[::-1])

    return np.concatenate(
        [
            _normal_from_angles(theta_diff, phi),
            _normal_from_angles(theta_near, phi + np.pi / 2.0),
            _normal_from_angles(theta_far, phi + np.pi / 2.0),
        ],
        axis=-1,
    ).astype(np.float32)


def encode_pa_png(q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Encode q/u as uint16 OpenCV BGR = [sin(2A), cos(2A), DoLP]."""
    rho, _ = dolp_aolp(q, u)
    direction_norm = np.maximum(rho, 1e-8)
    cos2a = q / direction_norm
    sin2a = u / direction_norm
    zero = rho <= 1e-8
    cos2a = np.where(zero, 1.0, cos2a)
    sin2a = np.where(zero, 0.0, sin2a)
    encoded = np.stack(
        [
            (sin2a + 1.0) * 0.5,
            (cos2a + 1.0) * 0.5,
            rho,
        ],
        axis=-1,
    )
    return np.rint(np.clip(encoded, 0.0, 1.0) * 65535.0).astype(np.uint16)


def decode_pa_png(encoded_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decode a PA-format uint8/uint16 OpenCV image into physical q/u."""
    if encoded_bgr is None or encoded_bgr.ndim != 3 or encoded_bgr.shape[-1] != 3:
        shape = None if encoded_bgr is None else encoded_bgr.shape
        raise ValueError(f"Expected HxWx3 PA encoded image, got {shape}")
    maximum = 255.0 if encoded_bgr.dtype == np.uint8 else 65535.0
    encoded = encoded_bgr.astype(np.float32) / maximum
    sin2a = encoded[..., 0] * 2.0 - 1.0
    cos2a = encoded[..., 1] * 2.0 - 1.0
    direction_norm = np.maximum(np.sqrt(sin2a * sin2a + cos2a * cos2a), 1e-8)
    rho = np.clip(encoded[..., 2], 0.0, 1.0)
    return project_qu(rho * cos2a / direction_norm, rho * sin2a / direction_norm)


def save_qu_artifact(
    output_root: os.PathLike | str,
    item_id: str,
    q: np.ndarray,
    u: np.ndarray,
    *,
    metadata: Mapping[str, object] | None = None,
    previews: bool = True,
) -> Path:
    """Save lossless float q/u plus interoperable 16-bit and visual previews."""
    output_root = Path(output_root)
    q, u = project_qu(q, u)
    qu_dir = output_root / "qu"
    encoded_dir = output_root / "encoded"
    qu_dir.mkdir(parents=True, exist_ok=True)
    encoded_dir.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, np.ndarray] = {"q": q.astype(np.float32), "u": u.astype(np.float32)}
    if metadata:
        payload["metadata_json"] = np.asarray(json.dumps(dict(metadata), sort_keys=True))
    artifact_path = qu_dir / f"{item_id}.npz"
    np.savez_compressed(artifact_path, **payload)
    if not cv2.imwrite(str(encoded_dir / f"{item_id}.png"), encode_pa_png(q, u)):
        raise OSError(f"Failed to write encoded artifact for {item_id}")

    if previews:
        preview_dir = output_root / "preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        rho, phi = dolp_aolp(q, u)
        dolp_u8 = np.rint(rho * 255.0).astype(np.uint8)
        aolp_u8 = np.rint(((phi + np.pi / 2.0) / np.pi) * 255.0).astype(np.uint8)
        cv2.imwrite(str(preview_dir / f"{item_id}_dolp.png"), dolp_u8)
        cv2.imwrite(str(preview_dir / f"{item_id}_aolp.png"), aolp_u8)
    return artifact_path


def load_qu_artifact(output_root: os.PathLike | str, item_id: str) -> Tuple[np.ndarray, np.ndarray]:
    path = Path(output_root) / "qu" / f"{item_id}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as payload:
        return project_qu(payload["q"], payload["u"])


def angular_error_deg(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    predicted = predicted / np.maximum(np.linalg.norm(predicted, axis=-1, keepdims=True), 1e-8)
    target = target / np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-8)
    dot = np.clip(np.sum(predicted * target, axis=-1), -1.0, 1.0)
    return np.rad2deg(np.arccos(dot))


def summarize_errors(errors: np.ndarray) -> Dict[str, float | int]:
    errors = np.asarray(errors)
    errors = errors[np.isfinite(errors)]
    if errors.size == 0:
        raise ValueError("No finite errors to summarize")
    return {
        "mean_deg": float(errors.mean()),
        "median_deg": float(np.median(errors)),
        "rmse_deg": float(np.sqrt(np.mean(errors**2))),
        "within_11_25_pct": float(np.mean(errors < 11.25) * 100.0),
        "within_22_5_pct": float(np.mean(errors < 22.5) * 100.0),
        "within_30_pct": float(np.mean(errors < 30.0) * 100.0),
        "n_pixels": int(errors.size),
    }


def wrapped_aolp_error_deg(
    q_pred: np.ndarray,
    u_pred: np.ndarray,
    q_gt: np.ndarray,
    u_gt: np.ndarray,
) -> np.ndarray:
    _, pred = dolp_aolp(q_pred, u_pred)
    _, gt = dolp_aolp(q_gt, u_gt)
    difference = np.rad2deg(pred - gt)
    return np.abs((difference + 90.0) % 180.0 - 90.0)


def write_json(path: os.PathLike | str, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
