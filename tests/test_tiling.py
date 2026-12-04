"""Small-image tiling and checkpoint compatibility checks on CPU."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
REFINER_CHECKPOINT = ROOT / "checkpoints/dolp_step010000.pt"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from predict_stage1 import predict_tiled
from predict_stage2 import predict_tile
from densepol.stage2.model import build_cascade_refiner, project_model_encoding


class IdentityPredictor:
    def predict(self, value):
        return value


class IdentityRefiner:
    def __call__(self, rgb, coarse):
        return coarse


class TilingTest(unittest.TestCase):
    def test_small_image_padding(self):
        image = torch.rand(3, 5, 9)
        base = predict_tiled(IdentityPredictor(), image, torch.device("cpu"), 16, 4, False)
        refined = predict_tile(IdentityRefiner(), image, image, 16, 4,
                               torch.device("cpu"), False)
        torch.testing.assert_close(base, image)
        torch.testing.assert_close(refined, image)

    @unittest.skipUnless(REFINER_CHECKPOINT.exists(),
                         "download the Stage II weights into checkpoints/ to run this check")
    def test_selected_refiner_loads_and_preserves_angles(self):
        checkpoint = torch.load(REFINER_CHECKPOINT, map_location="cpu")
        model = build_cascade_refiner(checkpoint["architecture"], checkpoint["num_coarse"],
                                     checkpoint["base_index"], checkpoint["base_channels"],
                                     checkpoint["residual_scale"], checkpoint["gated"],
                                     checkpoint["local_blocks"], checkpoint["refine_components"])
        model.load_state_dict(checkpoint["model"], strict=True)
        coarse = project_model_encoding(torch.rand(1, 3, 16, 16) * 2 - 1)
        with torch.inference_mode():
            prediction = model.eval()(torch.rand(1, 3, 16, 16), coarse)
        torch.testing.assert_close(prediction[:, 1:], coarse[:, 1:])


if __name__ == "__main__":
    unittest.main()
