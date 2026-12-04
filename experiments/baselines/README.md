# Feed-forward baselines

`feedforward/` has the training and evaluation code for the Restormer,
Uformer, NAFNet and MAE baselines. Install their extra dependencies with
`pip install -r requirements.txt` from this folder. Run each script with
`--help` to see its options, and pass the dataset root explicitly. Checkpoints
from one model do not load into another.

By default, `train.py` resizes images to 256 pixels. Use `--paper` to match
the settings in the paper's appendix (see the docstring at the top of
`feedforward/train.py`). The paper's final baselines were trained on
native-resolution crops with their own recorded settings, so the defaults
will not reproduce every number in its baseline table.

PolarAnything and GenPolar are external methods. Their code, training data
and weights are not included. Licenses for the vendored models are listed in
`THIRD_PARTY_NOTICES.md` at the repository root.
