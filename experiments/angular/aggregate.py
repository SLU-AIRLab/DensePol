#!/usr/bin/env python3
"""Aggregate DensePol angle-convergence results at the full-capture level."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


RESULTS_DEFAULT = Path("outputs/angular")

PHASE_METRICS = (
    "conv_qu_l2_mean",
    "conv_dolp_mae_mean",
    "conv_aolp_mae_deg_mean",
    "conv_aolp_weighted_mean_deg",
    "disjoint_qu_l2_mean",
    "disjoint_dolp_mae_mean",
    "disjoint_aolp_mae_deg_mean",
    "disjoint_aolp_weighted_mean_deg",
    "heldout_rmse_dn_mean",
    "heldout_nrmse_mean",
)

DIAGNOSTIC_METRICS = (
    "loo179_rmse_dn_mean",
    "loo179_nrmse_mean",
    "fullfit_residual_rmse_dn_mean",
    "fullfit_residual_nrmse_mean",
    "fullfit_residual_energy_fraction_mean",
    "valid_fraction",
    "saturated_fraction",
    "low_signal_fraction",
    "reference_dolp_gt1_fraction_valid",
)


def to_float(value: object) -> float:
    if value is None:
        return math.nan
    text = str(value).strip()
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def read_phase_rows(results: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted((results / "per_capture").glob("*.csv")):
        with path.open(newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def result_ids(directory: Path, suffix: str) -> set[str]:
    return {path.name[: -len(suffix)] for path in directory.glob(f"*{suffix}")}


def validate_result_set(results: Path) -> None:
    config_paths = sorted(results.glob("config_shard_*.json"))
    if not config_paths:
        raise ValueError(f"No shard configuration files found under {results}")
    configs = [json.loads(path.read_text()) for path in config_paths]
    normalized = []
    for config in configs:
        copy = dict(config)
        copy.pop("shard", None)
        copy.pop("captures_selected", None)
        normalized.append(json.dumps(copy, sort_keys=True))
    if len(set(normalized)) != 1:
        raise ValueError("Shard configurations differ; refusing to aggregate mixed analyses")

    nshards = int(configs[0]["nshards"])
    shard_ids = {int(config["shard"]) for config in configs}
    if len(configs) != nshards or shard_ids != set(range(nshards)):
        raise ValueError(
            f"Incomplete shard configs: found {sorted(shard_ids)}, expected 0..{nshards - 1}"
        )
    expected = sum(int(config["captures_selected"]) for config in configs)

    phase_ids = result_ids(results / "per_capture", ".csv")
    diagnostic_ids = result_ids(results / "diagnostics", ".json")
    if len(phase_ids) != expected or len(diagnostic_ids) != expected:
        raise ValueError(
            f"Incomplete result set: expected {expected}, per_capture={len(phase_ids)}, "
            f"diagnostics={len(diagnostic_ids)}"
        )
    if phase_ids != diagnostic_ids:
        raise ValueError("Per-capture and diagnostic capture IDs do not match")

    if bool(configs[0].get("compute_spectrum", False)):
        spectrum_ids = result_ids(results / "spectra", ".csv")
        if len(spectrum_ids) != expected or spectrum_ids != phase_ids:
            raise ValueError(
                f"Incomplete spectra: expected {expected}, found {len(spectrum_ids)}"
            )

    error_paths = sorted((results / "errors").glob("*.txt"))
    if error_paths:
        raise ValueError(f"Found {len(error_paths)} capture error logs under {results / 'errors'}")

    print(
        f"Validated complete result set: {expected} captures, {nshards} matching shard configs"
    )


def summarize_phases(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["capture_id"], int(row["n_angles"]))].append(row)

    summaries: list[dict[str, object]] = []
    for (capture_id, n_angles), group in sorted(grouped.items()):
        first = group[0]
        summary: dict[str, object] = {
            "capture_id": capture_id,
            "source": first["source"],
            "group_id": first["group_id"],
            "n_angles": n_angles,
            "n_phases": len(group),
            "sampled_pixels": int(first["sampled_pixels"]),
            "valid_pixels": int(first["valid_pixels"]),
            "aolp_pixels_dolp05": int(first["aolp_pixels_dolp05"]),
            "is_reference": int(first["is_reference"]),
        }
        for metric in PHASE_METRICS:
            values = np.asarray([to_float(row.get(metric)) for row in group], dtype=np.float64)
            values = values[np.isfinite(values)]
            if values.size:
                summary[f"{metric}_phase_median"] = float(np.median(values))
                summary[f"{metric}_phase_p05"] = float(np.percentile(values, 5.0))
                summary[f"{metric}_phase_p95"] = float(np.percentile(values, 95.0))
            else:
                summary[f"{metric}_phase_median"] = math.nan
                summary[f"{metric}_phase_p05"] = math.nan
                summary[f"{metric}_phase_p95"] = math.nan
        summaries.append(summary)
    return summaries


def bootstrap_group_mean(
    records: list[dict[str, object]],
    value_key: str,
    repetitions: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    by_source_group: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        value = to_float(record.get(value_key))
        if np.isfinite(value):
            by_source_group[str(record["source"])][str(record["group_id"])].append(value)

    if not by_source_group:
        return math.nan, math.nan

    total_sum = np.zeros(repetitions, dtype=np.float64)
    total_count = np.zeros(repetitions, dtype=np.float64)
    for source in sorted(by_source_group):
        groups = sorted(by_source_group[source])
        group_sums = np.asarray(
            [np.sum(by_source_group[source][group]) for group in groups], dtype=np.float64
        )
        group_counts = np.asarray(
            [len(by_source_group[source][group]) for group in groups], dtype=np.float64
        )
        sampled_indices = rng.integers(
            0, len(groups), size=(repetitions, len(groups)), endpoint=False
        )
        total_sum += np.sum(group_sums[sampled_indices], axis=1)
        total_count += np.sum(group_counts[sampled_indices], axis=1)
    draws = total_sum / total_count
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def dataset_summary(
    capture_summaries: list[dict[str, object]],
    bootstrap_repetitions: int,
    seed: int,
) -> list[dict[str, object]]:
    scopes = ["combined"] + sorted({str(row["source"]) for row in capture_summaries})
    rows: list[dict[str, object]] = []
    for scope in scopes:
        scoped = (
            capture_summaries
            if scope == "combined"
            else [row for row in capture_summaries if row["source"] == scope]
        )
        for n_angles in sorted({int(row["n_angles"]) for row in scoped}):
            budget_rows = [row for row in scoped if int(row["n_angles"]) == n_angles]
            for metric in PHASE_METRICS:
                value_key = f"{metric}_phase_median"
                values = np.asarray(
                    [to_float(row.get(value_key)) for row in budget_rows], dtype=np.float64
                )
                finite = values[np.isfinite(values)]
                if finite.size == 0:
                    continue
                if n_angles == 180 and metric.startswith("conv_"):
                    ci_low = ci_high = math.nan
                else:
                    metric_seed = seed + n_angles * 1009 + sum(ord(ch) for ch in metric + scope)
                    ci_low, ci_high = bootstrap_group_mean(
                        budget_rows,
                        value_key,
                        bootstrap_repetitions,
                        metric_seed,
                    )
                phase_lows = np.asarray(
                    [to_float(row.get(f"{metric}_phase_p05")) for row in budget_rows]
                )
                phase_highs = np.asarray(
                    [to_float(row.get(f"{metric}_phase_p95")) for row in budget_rows]
                )
                rows.append(
                    {
                        "scope": scope,
                        "evaluation": "angle_budget",
                        "n_angles": n_angles,
                        "metric": metric,
                        "capture_mean": float(np.mean(finite)),
                        "capture_median": float(np.median(finite)),
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "mean_phase_p05": float(np.nanmean(phase_lows)),
                        "mean_phase_p95": float(np.nanmean(phase_highs)),
                        "n_captures": int(finite.size),
                        "n_groups": len({str(row["group_id"]) for row in budget_rows}),
                    }
                )
    return rows


def read_diagnostics(results: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted((results / "diagnostics").glob("*.json")):
        rows.append(json.loads(path.read_text()))
    return rows


def diagnostic_summary(
    diagnostics: list[dict[str, object]],
    bootstrap_repetitions: int,
    seed: int,
) -> list[dict[str, object]]:
    scopes = ["combined"] + sorted({str(row["source"]) for row in diagnostics})
    rows: list[dict[str, object]] = []
    for scope in scopes:
        scoped = (
            diagnostics if scope == "combined" else [row for row in diagnostics if row["source"] == scope]
        )
        for metric in DIAGNOSTIC_METRICS:
            values = np.asarray([to_float(row.get(metric)) for row in scoped], dtype=np.float64)
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                continue
            ci_low, ci_high = bootstrap_group_mean(
                scoped,
                metric,
                bootstrap_repetitions,
                seed + sum(ord(ch) for ch in metric + scope),
            )
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "capture_mean": float(np.mean(finite)),
                    "capture_median": float(np.median(finite)),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "n_captures": int(finite.size),
                    "n_groups": len({str(row["group_id"]) for row in scoped}),
                }
            )
    return rows


def aggregate_spectra(results: Path) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for path in sorted((results / "spectra").glob("*.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                grouped[(row["source"], int(row["frequency_index"]))].append(
                    float(row["power_relative_to_physical_harmonic"])
                )
    rows: list[dict[str, object]] = []
    sources = sorted({source for source, _ in grouped})
    for source in sources + (["combined"] if sources else []):
        frequencies = sorted(
            {
                frequency
                for (row_source, frequency) in grouped
                if source == "combined" or row_source == source
            }
        )
        for frequency in frequencies:
            values: list[float] = []
            for (row_source, row_frequency), row_values in grouped.items():
                if row_frequency == frequency and (source == "combined" or row_source == source):
                    values.extend(row_values)
            array = np.asarray(values, dtype=np.float64)
            rows.append(
                {
                    "scope": source,
                    "frequency_index": frequency,
                    "relative_power_mean": float(np.mean(array)),
                    "relative_power_median": float(np.median(array)),
                    "relative_power_p05": float(np.percentile(array, 5.0)),
                    "relative_power_p95": float(np.percentile(array, 95.0)),
                    "n_captures": int(array.size),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_DEFAULT)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260713)
    args = parser.parse_args()

    validate_result_set(args.results)
    phase_rows = read_phase_rows(args.results)
    if not phase_rows:
        raise SystemExit(f"No per-capture CSV files found under {args.results}")
    capture_summaries = summarize_phases(phase_rows)
    summaries = dataset_summary(capture_summaries, args.bootstrap, args.seed)
    diagnostics = read_diagnostics(args.results)
    diagnostic_rows = diagnostic_summary(diagnostics, args.bootstrap, args.seed)

    write_csv(args.results / "capture_summary.csv", capture_summaries)
    write_csv(args.results / "summary.csv", summaries)
    write_csv(args.results / "diagnostic_summary.csv", diagnostic_rows)
    spectra = aggregate_spectra(args.results)
    if spectra:
        write_csv(args.results / "spectrum_summary.csv", spectra)

    print(
        f"Aggregated {len({row['capture_id'] for row in phase_rows})} captures: "
        f"{len(capture_summaries)} capture-budget rows, {len(summaries)} summary rows"
    )


if __name__ == "__main__":
    main()
