# Benchmarks

All numbers below are **real measurements** from runs of this repository on
the reference development container: **2 vCPU (x86_64), 4 GB RAM, Python
3.12, torch 2.15.0+cpu, opencv 5.1, yolo11n / yolo11n-pose**. Hardware varies
wildly — rerun on your own machine before quoting any number:

```bash
python examples/07_full_pipeline.py --source data/samples/one-by-one-person-detection.mp4
```

## End-to-end pipeline (real pedestrian video, 768x432, CPU)

Measured over a 60-second continuous run processing every frame (offline mode):

| Stage | Latency (EMA, steady state) |
|---|---|
| YOLO11n detection (640 px) | ~56 ms/frame |
| YOLO11n-pose (640 px, 1 person) | ~62 ms/frame |
| Feature extraction + activity + behavior + crowd | ~2 ms/frame |
| **Total pipeline** | **~120 ms/frame (~8.3 fps)** |

Run details: 571 frames processed, 0 reader drops (offline backpressure
mode), 1 tracked person, live events flowing into SQLite
(`behavior_events`, `activity_records`, `crowd_snapshots`).

Notes:
* The first detection call includes model load + warmup (~1.5 s);
  steady-state numbers exclude it.
* Live-camera mode paces at `processing.target_fps` and analyzes only the
  freshest frame; offline (file) mode processes **every** frame at CPU speed.

## Activity model inference (trained LSTM, CPU)

* Window (32 frames x 24 features) forward pass: **~0.35 ms mean, 0.41 ms
  p95** (measured by `ml/evaluation/evaluate.py`).
* Training on the synthetic dataset (560 samples, 20-25 epochs, early
  stopping): **< 60 s wall-clock** on the same 2-vCPU container.

## Honest scope

* Numbers describe THIS container; multi-core servers and any GPU will
  differ substantially.
* Pose latency scales with person count (MediaPipe backend runs one model
  per person crop and is strictly slower than YOLO-pose).
* These are pipeline-throughput measurements, not accuracy claims — see
  docs/MODELS.md for the evaluation story and its synthetic-data caveat.
