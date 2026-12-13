# Datasets

## Synthetic (shipped, no download)

`ml/datasets/synthetic.py` generates labeled pose windows by animating
skeletons with physically calibrated kinematics (walking ≈ 1.2–1.6 m/s,
running ≈ 3–4 m/s at the reference camera scale) and pushing them through
the **same feature pipeline** the live system uses. Purpose: validate the
training loop, architecture and serving path. Metrics on it describe the
synthetic domain only.

## NTU RGB+D 120 (recommended for real training)

* Access: registration + license agreement at the authors' site
  (https://rose1.ntu.edu.sg/dataset/actionRecognition/). Files are NOT
  redistributed and this loader downloads nothing.
* Loader: `ml/datasets/ntu.py` — parses official `.skeleton` files
  (25 joints) or preprocessed `(N, T, 25, 3)` arrays, maps NTU joints onto
  the platform's COCO-17 schema, and converts 3D coordinates into a
  normalized pseudo-frame so the runtime feature extractor consumes it
  unchanged.
* **You must supply a verified `action_map`** (NTU action id → platform
  label) built from the official action list shipped with your dataset
  copy. Do not trust third-party id lists.
* Usage:
  ```bash
  python -m ml.training.train_activity --dataset ntu \
      --data /path/to/skeletons --action-map my_action_map.json
  ```

## Other options

* Kinetics / UCF / charades: video-level action datasets; integrating them
  means running pose extraction offline first (the repository's pipeline can
  do that) — see docs/DEVELOPMENT.md for the recipe.
* Your own recordings: label windows with the seven activity classes,
  export pose features via `PoseFeatureExtractor`, and subclass
  `ActivityDataset` (~30 lines).

Respect every dataset's license and access conditions; none of them are
redistributed here.
