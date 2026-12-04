# Manifest schema

## Dataset manifest

`data/processed/manifest.csv` has one row per image pair. Paths are relative
to `data/processed` and use `/` separators.

| Column | Meaning |
|---|---|
| `sample_id`, `dst_name` | Sample identifier and PNG basename |
| `logical_split` | `train`, `val`, or `test` |
| `origin` | `pool`, `dome`, `additional`, or `synth` |
| `group_id`, `group_unit` | Group kept entirely within one split |
| `source_capture_id` | Parent capture ID (the burst ID for outdoor pairs) |
| `object_id`, `pose_id`, `quadrant` | Object, pose and quadrant, where known |
| `synthetic_seed`, `synthetic_scene_id` | Rendering identifiers for synthetic rows |
| `split_rank_sha256` | Rank used for the split assignment (see below) |
| `decoded_rgb_sha256` | Hash of the decoded RGB image in OpenCV BGR order, including shape and dtype |
| `rgb_path`, `encoded_path` | Relative paths to the image files |
| `rgb_sha256`, `encoded_sha256` | SHA-256 of the stored file bytes |
| `height`, `width`, `storage_dtype` | Image format |

The dataset package also contains `files.csv` and `SHA256SUMS`, which list
every image file, and `audit.json`, which records counts, manifest checksums
and cross-split checks.

## Split assignment

Each group is ranked by the SHA-256 of
`DensePol-corrected-v1|seed=42|<origin>|<group_id>`. Within each source, the
lowest-ranked groups go to test, the next ones to validation, and the rest to
training. Each held-out split gets 32 tabletop groups, 2 objects, 2 outdoor
bursts and 3 synthetic scenes.

## Manifests in this repository

- `manifests/sample_provenance.csv` adds each pair's raw capture ID, its
  quadrant coordinates, and how they were matched. Join it on `sample_id`. For
  outdoor pairs it gives the individual stack as well as the burst used for
  the split. Blank fields mean unknown or not applicable.
- `manifests/raw_captures.csv` has one row per raw capture: its ID, source,
  frame count, available metadata and archive path.
- `manifests/raw_frames.csv` lists the frames of each raw capture in their
  original order. Blank byte counts mean the file sizes were not measured;
  checksums are computed when the archives are exported.
- `manifests/capture_timing.csv` gives host-side timing per capture (see
  `ACQUISITION.md`).
- `manifests/raw_metadata_files.csv` lists checksums and paths for the angle,
  timing and robot-pose metadata files.
