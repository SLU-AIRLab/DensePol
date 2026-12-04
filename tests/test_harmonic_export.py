from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("harmonic_export", ROOT / "tools/fit_polarization.py")
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)


class HarmonicExportTest(unittest.TestCase):
    def test_streamed_statistics_match_direct_least_squares_and_residuals(self):
        rng = np.random.default_rng(23)
        angles = np.arange(180) + rng.uniform(-0.1, 0.1, 180)
        basis = fit.design(angles)
        truth = rng.normal(size=(3, 12))
        values = basis @ truth + rng.normal(scale=0.03, size=(180, 12))
        rhs = (basis.T @ values).reshape(3, 2, 2, 3)
        beta, rmse = fit.solve_statistics(basis.T @ basis, rhs,
                                         (values ** 2).sum(axis=0).reshape(2, 2, 3), 180)
        expected, *_ = np.linalg.lstsq(basis, values, rcond=None)
        residual = np.sqrt(np.mean((values - basis @ expected) ** 2, axis=0))
        np.testing.assert_allclose(beta.reshape(3, 12), expected, atol=1e-12)
        np.testing.assert_allclose(rmse.ravel(), residual, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
