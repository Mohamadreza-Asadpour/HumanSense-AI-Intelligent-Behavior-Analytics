"""System routes: health, status, metrics."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from app import __version__
from app.api.deps import get_manager, get_repositories
from app.api.schemas.schemas import HealthOut, SystemMetricsOut, SystemStatusOut

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthOut)
def health(request: Request) -> HealthOut:
    """Liveness probe (no database access — safe for orchestrators)."""
    settings = request.app.state.settings
    return HealthOut(
        status="ok",
        version=__version__,
        environment=settings.app.environment,
    )


@router.get("/api/v1/system/status", response_model=SystemStatusOut)
def system_status(request: Request) -> SystemStatusOut:
    settings = request.app.state.settings
    repositories = get_repositories(request)
    manager = get_manager(request)
    db_healthy = repositories.db.health_check()
    running = manager.running_cameras()
    started_at: float = request.app.state.started_at
    return SystemStatusOut(
        status="healthy" if db_healthy else "degraded",
        version=__version__,
        environment=settings.app.environment,
        database="connected" if db_healthy else "unavailable",
        cameras_running=len(running),
        cameras_total=len(repositories.cameras.list_cameras()),
        uptime_seconds=round(time.time() - started_at, 1),
    )


@router.get("/api/v1/system/metrics", response_model=SystemMetricsOut)
def system_metrics(request: Request) -> SystemMetricsOut:
    manager = get_manager(request)
    running = manager.running_cameras()
    cameras = [manager.camera_status(camera_id) for camera_id in running]

    fps_values = [c.get("fps", 0.0) for c in cameras]
    people = sum(c.get("people_count", 0) for c in cameras)
    frames = sum(c.get("frames_processed", 0) for c in cameras)
    dropped = sum((c.get("stream_health") or {}).get("frames_dropped", 0) for c in cameras)
    return SystemMetricsOut(
        processing_fps=round(sum(fps_values), 2),
        people_count=people,
        frames_processed=frames,
        frames_dropped=dropped,
        latency_ms=_average_latency(cameras),
        models=manager.model_stats(),
        cameras=cameras,
    )


def _average_latency(cameras: list[dict]) -> dict[str, float]:
    totals: dict[str, list[float]] = {}
    for camera in cameras:
        for key, value in (camera.get("latency_ms") or {}).items():
            totals.setdefault(key, []).append(value)
    return {key: round(sum(values) / len(values), 2) for key, values in totals.items() if values}
