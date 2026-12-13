# Changelog

All notable changes to HumanSense AI are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] — 2026-12-13

Initial public development release.

### Added

**Core platform**
- Video input subsystem: webcam, file and RTSP sources; asynchronous
  buffered reader with automatic reconnection, stream health reporting,
  fps estimation and frame-drop accounting.
- Person detection via Ultralytics YOLO (CPU-first, device auto-resolution,
  configurable confidence/IoU/image size).
- Multi-person tracking via BYTETrack (Ultralytics implementation) with a
  deterministic IoU/Hungarian fallback tracker; persistent track state with
  trajectory history and expiry.
- Pose estimation with two backends: YOLO-pose (multi-person, default) and
  MediaPipe (per-track crops, optional install); COCO-17 landmark schema;
  geometry utilities (joint angles, torso orientation, polygon zones).
- Activity recognition: 24-dim fps-independent pose feature contract,
  per-track temporal sequence builder, rule-based baseline classifier and
  LSTM/GRU classifier with checkpoint loading and "unknown" uncertainty
  handling.
- Fall detection: temporal state machine (normal → possible fall →
  confirmed → cooldown) with hip-velocity dynamics evidence, episode
  evidence transfer across tracker id switches, and a static-lying guard
  that never confirms a fall without dynamics.
- Anomaly detection: extensible detector framework emitting neutral labels
  (sudden_motion, unusual_movement, prolonged_inactivity,
  unexpected_activity_transition) with statistical z-score baselines and
  cooldown dedup.
- Crowd analytics: polygon zones, threshold-based density classification,
  per-camera snapshot history.
- Movement analytics: per-second normalized speeds, path efficiency,
  inactivity, zone transitions; aggregate summaries.
- Event engine: typed events with severity classification, cooldown-based
  deduplication, snapshot hooks and a thread-safe pub/sub bus.

**Backend**
- FastAPI application: system/health, camera management, video upload
  (validated), detection runtime config, analytics, events; OpenAPI docs;
  WebSocket endpoints for live annotated frames and the event stream.
- SQLAlchemy 2.0 schema (9 tables, indexed) + Alembic migration; SQLite
  development default, PostgreSQL-compatible.
- Layered YAML + environment configuration with startup validation;
  structured logging (JSON option, rotating files); graceful shutdown.

**Frontend**
- React 18 + TypeScript + Vite + Tailwind dashboard: overview, live
  monitoring (WebSocket video + tracks), activity/crowd analytics
  (Recharts), event management, camera management, system performance.
  Honest loading/error/empty states; no fabricated data.

**ML pipeline**
- Dataset interfaces, synthetic pose-sequence generator routed through the
  real feature pipeline, NTU RGB+D 120 loader (registered access, mapping
  documented), CPU training loop with early stopping, evaluation reports
  with per-class metrics and confusion-matrix plots, checkpoint format with
  embedded metadata.

**Infrastructure**
- Multi-stage Dockerfile (frontend build + CPU torch runtime, healthcheck),
  docker-compose with persistent volumes, GitHub Actions CI (ruff, mypy,
  pytest with coverage gate, frontend build, docker build), issue/PR
  templates, Makefile, MIT license.

### Notes
- Model weights and datasets are **not** redistributed; see docs/MODELS.md
  and docs/DATASETS.md for download and licensing.
- The shipped activity checkpoint is trained on synthetic data; its metrics
  describe that domain only.
