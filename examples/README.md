# Runnable examples

All examples accept `--source` (webcam index, video file or rtsp:// URL),
`--config` (YAML override file) and work without editing source code.
Run from the repository root:

| Example | Command |
|---|---|
| 1. Webcam human detection | `python examples/01_webcam_detection.py --source 0` |
| 2. Multi-person tracking | `python examples/02_tracking.py --source data/samples/one-by-one-person-detection.mp4` |
| 3. Pose estimation | `python examples/03_pose_estimation.py --source 0` |
| 4. Fall detection | `python examples/04_fall_detection.py --source <video>` |
| 5. Crowd density | `python examples/05_crowd_density.py --source 0` |
| 6. Activity recognition | `python examples/06_activity_recognition.py --source <video>` |
| 7. Full pipeline | `python examples/07_full_pipeline.py --source <video> --show` |

Weights: `make weights` (downloads yolo11n.pt + yolo11n-pose.pt).
Press `q` in preview windows to quit. Use `--no-show` (default) for headless runs.
