# Models

## What ships / what you download

| Model | Shipped? | Download |
|---|---|---|
| yolo11n.pt (detection) | no | `make weights` (Ultralytics assets, AGPL-3.0 — see licensing note) |
| yolo11n-pose.pt (pose) | no | `make weights` |
| pose_landmarker task (MediaPipe backend) | no | auto-fetched by MediaPipe on first use |
| activity_lstm.pt (activity) | trained checkpoint — see caveat | `python -m ml.training.train_activity` |

**Licensing note:** Ultralytics YOLO weights/code are AGPL-3.0. This
repository's own code is MIT; AGPL applies to the Ultralytics components.
For commercialclose-source deployments, license Ultralytics separately or swap
`app/detection/yolo_detector.py` for another detector behind the same
interface.

## Activity recognition model

* Architecture: 1-layer LSTM (hidden 64) → MLP head, softmax over 7 classes
  (`standing, walking, running, sitting, lying, bending, falling`).
* Input: (T=32, F=24) windows from `app.activity.feature_extractor`
  (`FEATURE_NAMES` is the frozen contract).
* Checkpoint format: `{format, version, classes, feature_names, config,
  training, state_dict}` — hyperparameters embedded so inference can
  rebuild the exact architecture.
* Output: probabilities; below `activity.unknown_threshold` (default 0.5)
  the runtime reports `unknown` instead of pretending certainty.
* Runtime source is honest: API exposes `activity_classifier_source` as
  `lstm` or `rule-based`; the two are never conflated.

## Evaluation — and its honest caveat

`python -m ml.training.train_activity --dataset synthetic` prints full
per-class precision/recall/F1, a confusion matrix, and inference latency,
and saves `ml/evaluation/reports/`. The **shipped checkpoint was trained on
synthetic data** (last run: test accuracy 0.94, main confusion
standing↔walking; inference 0.35 ms/window). Those metrics describe the
synthetic domain — they do **not** estimate real-world performance. For
real evaluation, train and evaluate on NTU RGB+D 120 (docs/DATASETS.md) or
your own labeled video. Never quote the synthetic numbers as benchmark
results.

## Fall detection (not a learned model — by design)

The fall detector is an interpretable state machine (NORMAL → POSSIBLE_FALL
→ FALL_CONFIRMED → COOLDOWN). Signals: bbox aspect ratio, torso angle,
hip-height dynamics (per second), temporal persistence (`confirm_window`).
Priority metric is **recall with controlled false positives**: confirmation
requires dynamics + persistence; a person who is horizontal from their
first frame is reported as `fall_suspected` (`static_lying`), never
confirmed. Known failure cases: falls partially occluded behind furniture;
very slow slides from a chair; camera-mounted-at-45° scenes (tune
thresholds per camera).

## Known limitations

* YOLO-pose keypoints degrade in crowds (occlusion) — downstream analyzers
  handle missing/low-confidence landmarks but accuracy drops.
* The rule-based activity baseline is calibrated for typical fixed indoor
  cameras (~378 px person height); retune thresholds per geometry.
