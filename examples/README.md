# Example image

`train_sample/` holds one image pair from the training split: the RGB input,
its polarization target in the dataset's encoding, and `sample.json` with the
pair's ID, split, source and checksums. It is a copy for quick testing and is
not part of the evaluation splits.

Download the pretrained weights into `checkpoints/` first (see the main
README), then run:

```bash
export BASE_MODEL=/path/to/stable-diffusion-2-1-base
bash scripts/predict.sh examples/train_sample/RGB outputs/example
```

Inference needs a CUDA GPU. Because this image comes from the training set,
use it to check that everything runs, not to judge accuracy.
