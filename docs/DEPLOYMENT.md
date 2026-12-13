# Deployment

## Single container (default)

```bash
docker compose up --build
# Dashboard: http://localhost:8000  · API docs: /docs
```

The image builds the frontend, installs CPU torch, runs
`alembic upgrade head`, then uvicorn with a healthcheck. Volumes persist
data/, snapshots/, logs/, ml/checkpoints/.

## PostgreSQL

Comment-in the `db` service in docker-compose.yml and set:

```bash
HUMANSENSE_DATABASE__URL=postgresql+psycopg2://humansense:change_me@db:5432/humansense
```

## Configuration surface

Everything is env-overridable (`HUMANSENSE_SECTION__KEY`), e.g.:

```bash
HUMANSENSE_SERVER__PORT=8080
HUMANSENSE_DETECTION__CONFIDENCE=0.5
HUMANSENSE_PROCESSING__TARGET_FPS=5
HUMANSENSE_LOGGING__JSON_LOGS=true
```

## Sizing guidance (CPU)

* 2 vCPU / 4 GB: one camera at ~8 fps (yolo11n + yolo11n-pose @640) — see
  docs/BENCHMARKS.md for the measured reference numbers on this class of
  machine. Scale cores ≈ linearly with camera count, or lower target_fps /
  image_size per camera.

## GPU (optional)

Install a CUDA torch build in the image, set
`HUMANSENSE_DETECTION__DEVICE=cuda`, and remove the CPU extra-index from the
Dockerfile pip line. No code changes needed — device resolution and the
ModelManager handle it.

## Operations checklist

* Secrets via environment only (never in committed YAML).
* Set `HUMANSENSE_SERVER__CORS_ORIGINS` to your dashboard origin(s).
* Snapshot retention: `storage.snapshot_retention_hours`.
* Logs rotate (size-based) and can emit JSON for log shippers.
* The platform is single-node; one process per machine (scaling is roadmap).
