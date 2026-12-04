"""Verify circular angles, protocol identity, and strict benchmark coverage."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluation", ROOT / "scripts/evaluate.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class MetricsTest(unittest.TestCase):
    def test_circular_wrap(self):
        error = evaluation.angular_error_deg(np.deg2rad(np.array([179., 1., 90.])),
                                             np.deg2rad(np.array([1., 179., 0.])))
        np.testing.assert_allclose(error, [2., 2., 90.], atol=1e-10)

    def test_missing_predictions_are_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["gt", "pred"]:
                (root / name).mkdir()
            image = np.full((8, 8, 3), 128, dtype=np.uint8)
            for name in ["a", "b"]:
                cv2.imwrite(str(root / "gt" / (name + ".png")), image)
            cv2.imwrite(str(root / "pred/a.png"), image)
            result = subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"),
                                     "--gt-dir", str(root / "gt"), "--pred-dir", str(root / "pred"),
                                     "--output-dir", str(root / "out")], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing predictions", result.stderr)
            self.assertFalse((root / "out/metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
