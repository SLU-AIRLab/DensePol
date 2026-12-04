#!/usr/bin/env python3
"""Small synthetic checks for the angle-convergence implementation."""

from __future__ import annotations

import numpy as np

import analyze


def test_exact_recovery() -> None:
    angles = np.arange(180, dtype=np.float64)
    design = analyze.design_matrix(angles)
    rng = np.random.default_rng(7)
    beta_true = np.vstack(
        [
            rng.uniform(20.0, 200.0, size=100),
            rng.uniform(-10.0, 10.0, size=100),
            rng.uniform(-10.0, 10.0, size=100),
        ]
    )
    values = design @ beta_true
    beta_fit, _ = analyze.fit_ols(design, values)
    np.testing.assert_allclose(beta_fit, beta_true, atol=1e-10, rtol=1e-10)

    for n_angles in analyze.ANGLE_COUNTS:
        for _, indices in analyze.unique_rotations(n_angles):
            beta_sparse, _ = analyze.fit_ols(design[indices], values[indices])
            np.testing.assert_allclose(beta_sparse, beta_true, atol=1e-9, rtol=1e-9)


def test_balanced_and_disjoint() -> None:
    expected_unique_phases = {4: 45, 8: 45, 16: 45, 32: 45, 90: 2}
    for n_angles, expected in expected_unique_phases.items():
        rotations = analyze.unique_rotations(n_angles)
        assert len(rotations) == expected
        shift = analyze.DISJOINT_SHIFTS[n_angles]
        for _, indices in rotations:
            paired = np.sort((indices + shift) % 180)
            assert np.intersect1d(indices, paired).size == 0


def test_circular_aolp() -> None:
    degrees_a = np.asarray([1.0, 89.0, -89.0])
    degrees_b = np.asarray([179.0, 1.0, 89.0])
    difference = np.rad2deg(
        analyze.circular_aolp_difference(np.deg2rad(degrees_a), np.deg2rad(degrees_b))
    )
    np.testing.assert_allclose(difference, [2.0, 88.0, 2.0], atol=1e-10)


def test_heldout_sufficient_statistics() -> None:
    angles = np.arange(180, dtype=np.float64)
    design = analyze.design_matrix(angles)
    rng = np.random.default_rng(19)
    beta_true = np.vstack(
        [
            rng.uniform(50.0, 150.0, size=40),
            rng.uniform(-15.0, 15.0, size=40),
            rng.uniform(-15.0, 15.0, size=40),
        ]
    )
    values = (design @ beta_true + rng.normal(0.0, 2.0, size=(180, 40))).astype(np.float32)
    beta_ref, full_rhs = analyze.fit_ols(design, values)
    full_gram = design.T @ design
    full_y2 = np.sum(np.square(values, dtype=np.float64), axis=0)
    reference_mean = beta_ref[0]

    indices = analyze.balanced_base_indices(16)
    beta_sparse, rhs_sparse = analyze.fit_ols(design[indices], values[indices])
    stats = analyze.heldout_prediction_stats(
        beta_sparse,
        indices,
        rhs_sparse,
        values[indices],
        full_gram,
        full_rhs,
        full_y2,
        reference_mean,
        np.ones(values.shape[1], dtype=bool),
    )

    heldout = np.setdiff1d(np.arange(180), indices)
    direct_residual = values[heldout] - design[heldout] @ beta_sparse
    direct_rmse = np.sqrt(np.mean(np.square(direct_residual), axis=0))
    np.testing.assert_allclose(stats["heldout_rmse_dn_mean"], np.mean(direct_rmse), atol=1e-9)


def main() -> None:
    test_exact_recovery()
    test_balanced_and_disjoint()
    test_circular_aolp()
    test_heldout_sufficient_statistics()
    print("All synthetic analysis tests passed.")


if __name__ == "__main__":
    main()
