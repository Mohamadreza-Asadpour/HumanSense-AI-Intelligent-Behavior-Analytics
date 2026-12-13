<div align="center">

# HumanSense AI

### Advanced Human Behavior Analysis & Intelligent Video Analytics Platform

Detection · Multi-person tracking · Pose estimation · Activity recognition ·
Fall detection · Anomaly screening · Crowd analytics · Real-time dashboard

`Python 3.10+` · `FastAPI` · `React 18` · `YOLO11` · `CPU-first`

</div>

> **Status: development release 0.1.0** — the platform is fully functional
> end-to-end (verified on real pedestrian video at ~8 fps on 2 CPU cores).
> ML models are not redistributed; see [docs/MODELS.md](docs/MODELS.md).

---

## What it does

HumanSense AI turns raw video streams into structured behavioral
intelligence. It does **not** identify people: track ids are temporary,
session-scoped integers and no biometric data is ever stored.

| Capability | Approach | Output |
|---|---|---|
| Human detection | YOLO11 (Ultralytics) | boxes + confidence |
| Multi-person tracking | BYTETrack + deterministic IoU fallback | persistent track ids, trajectories |
| Pose estimation | YOLO-pose (multi-person) / MediaPipe (optional) | 17 COCO keypoints |
| Activity recognition | rule-based baseline + LSTM/GRU (trained checkpoint) | 7 classes + confidence + `unknown` |
| Fall detection | temporal state machine with dynamics evidence | suspected → confirmed, never on posture alone |
| Anomaly screening | statistical detectors | *neutral* labels only (`unusual_movement`, `sudden_motion`, …) |
| Crowd analytics | polygon zones, count thresholds | density level per zone |
| Movement analytics | per-second normalized kinematics | speed, distance, path efficiency, zone transitions |
| Events | typed engine with cooldown dedup | 13 event types, severity, snapshots |
| Dashboard | React 18 + Recharts + WebSockets | 7 live pages |

**Ethics & accuracy statement.** Anomaly scores are statistical screening
signals — never judgments about a person's intent or character. All CV
predictions are probabilistic and can be wrong; they must not be treated as
definitive judgments about human intent or safety. No facial recognition,
no identity re-identification, no biometric database — by design and policy.

## Architecture

```mermaid
flowchart TD
    A[Video input<br/>webcam / file / RTSP] --> B[AsyncVideoSource<br/>buffering + reconnection + health]
    B --> C[Frame preprocessing<br/>resolution cap]
    C --> D[YOLO person detection]
    D --> E[Multi-person tracking<br/>BYTETrack / IoU]
    E --> F[Pose estimation<br/>YOLO-pose / MediaPipe]
    F --> G[Feature extraction<br/>24-dim fps-independent]
    G --> H[Temporal sequence]
    H --> I[Activity recognition<br/>rule baseline / LSTM]
    H --> J[Fall state machine]
    E --> K[Movement analytics]
    K --> L[Anomaly detectors<br/>neutral labels]
    E --> M[Crowd + zones]
    I & J & L & M --> N[Event engine<br/>dedup · severity · snapshots]
    N --> O[(Database<br/>SQLAlchemy + Alembic)]
    N --> P[Event bus]
    P --> Q[FastAPI + WebSocket]
    Q --> R[React dashboard]
    C -. annotated frames .-> Q
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
API: [docs/API.md](docs/API.md) · Models: [docs/MODELS.md](docs/MODELS.md)

## Screenshots

> **Screenshot placeholders** — the captures below have not been added yet.
> Run the stack, capture your own, and replace this section.

| Overview dashboard | Live monitoring |
|---|---|
| `docs/assets/screenshot-overview.png` (placeholder) | `docs/assets/screenshot-live.png` (placeholder) |

## Quick start (CPU, ~5 minutes)

> **Python 3.10.x is required.** This project targets Python 3.10
> exclusively (`requires-python = ">=3.10,<3.11"`). Do not use 3.11/3.12+.

Verify your interpreter first:

```powershell
python --version   # expected: Python 3.10.x (e.g. Python 3.10.11)
```

### Linux / macOS

```bash
# 1. Python 3.10 environment
python3.10 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
```

### Windows (PowerShell)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### Install (all platforms)

# 2. Dependencies (CPU torch; ~2 GB download the first time)
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pip install -e ".[dev]"

# 3. Model weights (~12 MB)
make weights        # or: curl -L -o ml/checkpoints/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
                    #     curl -L -o ml/checkpoints/yolo11n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt

# 4. Database schema
alembic upgrade head

# 5. Optional: train the activity model (CPU, ~1 min, synthetic data)
python -m ml.training.train_activity --dataset synthetic

# 6. Run everything
python -m app.main                 # API + dashboard on http://localhost:8000
cd frontend && npm install && npm run build   # dashboard build (optional — served at /)
```

Open **http://localhost:8000** (dashboard) or **http://localhost:8000/docs**
(interactive OpenAPI). Add a camera in the dashboard or:

```bash
curl -X POST localhost:8000/api/v1/cameras -H "Content-Type: application/json" \
     -d '{"id": "cam_1", "name": "Demo", "source": "0", "target_fps": 10}'
curl -X POST localhost:8000/api/v1/cameras/cam_1/start
```

### Windows (PowerShell)

```powershell
# (in the already-activated 3.10 venv from above)
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pip install -e ".[dev]"
make weights 2>$null; if ($LASTEXITCODE -ne 0) { curl.exe -L -o ml\checkpoints\yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt }
alembic upgrade head
python --version   # must start with: Python 3.10
python -m app.main
```

### Docker

```bash
docker compose up --build     # migrations + API + dashboard on :8000
```

### GPU (optional)

Install a CUDA build of torch first ([pytorch.org](https://pytorch.org/get-started/locally/)),
then set `HUMANSENSE_DETECTION__DEVICE=cuda`. Everything else is identical.

## Try the demos

```bash
# All examples accept --source 0 (webcam), a video file, or rtsp://... ; --show renders video
python examples/01_webcam_detection.py --source 0 --show
python examples/02_tracking.py --source <video> --show
python examples/03_pose_estimation.py --source 0 --show
python examples/04_fall_detection.py --source <video> --show
python examples/05_crowd_density.py --source 0 --show
python examples/06_activity_recognition.py --source <video> --show
python examples/07_full_pipeline.py --source <video> --show
```

## Testing & quality

```bash
pytest tests/unit tests/integration        # deterministic suite (mock models)
pytest tests/system                        # system tests (skips without weights)
ruff check app ml tests && ruff format --check app ml tests
mypy app ml
pytest tests/unit tests/integration --cov=app --cov=ml --cov-report=term
```

Measured on this repository (2 vCPU, 4 GB RAM, Python 3.12): **130+ tests**,
lint/type gates in CI (`.github/workflows/ci.yml`), coverage gate ≥ 85% for
core logic in CI. Real-inference measurements: see docs/BENCHMARKS.md.

## Configuration

Layered: `config/default.yaml` → `config/<env>.yaml` → environment
variables (`HUMANSENSE_SECTION__KEY=value`) → API overrides. All values are
validated at startup — see the annotated
[config/default.yaml](config/default.yaml) and [.env.example](.env.example).

## Project layout

```
app/            core · detection · tracking · pose · activity · behavior
                crowd · analytics · processing · events · database · api
ml/             datasets · training · evaluation · inference · checkpoints
frontend/       React 18 + TS + Vite + Tailwind dashboard (7 pages)
config/         default / development / production YAML
migrations/     Alembic
tests/          unit · integration · system (pytest)
examples/       7 runnable demos
docs/           ARCHITECTURE · API · MODELS · DATASETS · DEVELOPMENT
                DEPLOYMENT · ROADMAP · BENCHMARKS
```

## Limitations (honest scope)

* Crowd density is a **bounding-box count approximation**, not calibrated
  occupancy; movement speeds are **frame-normalized units**, not m/s
  (real-world units need camera calibration).
* The shipped activity checkpoint is trained on **synthetic data**; its
  metrics describe that domain only. Train on NTU RGB+D 120 or your own
  recordings for real deployments (docs/DATASETS.md).
* Bounding-box overlap during multi-person occlusion can merge/split tracks.
* Single-node design: one process per server; horizontal scaling is roadmap.

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) — camera calibration, line-crossing
counting, heatmap analytics, multi-node processing, transformer activity
models, on-device export.

## Contributing & license

[CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) ·
[CHANGELOG.md](CHANGELOG.md) · MIT ([LICENSE](LICENSE)).
Suggested commit sequence for first-time setup is in CONTRIBUTING.md.
