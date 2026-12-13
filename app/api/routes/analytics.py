"""Analytics routes: overview, activities, crowd, movement, falls."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.activity.classifier import create_activity_classifier
from app.api.deps import get_manager, get_repositories, get_settings
from app.api.schemas.schemas import (
    ActivitiesOut,
    CrowdOut,
    EventOut,
    FallsOut,
    MovementOut,
    OverviewOut,
)

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


@router.get("/overview", response_model=OverviewOut)
def overview(request: Request) -> OverviewOut:
    settings = get_settings(request)
    repositories = get_repositories(request)
    manager = get_manager(request)

    cameras = repositories.cameras.list_cameras()
    running = manager.running_cameras()

    people = 0
    fps = 0.0
    crowd_level = "unknown"
    for camera_id in running:
        status = manager.camera_status(camera_id)
        people += status.get("people_count", 0)
        fps += status.get("fps", 0.0)
        latest = manager.get_processor(camera_id).latest_analysis()
        if latest is not None and latest.crowd is not None:
            crowd_level = latest.crowd.overall_level
            break

    event_stats = repositories.events.statistics(hours=24.0)
    active_stats = repositories.events.statistics(hours=1.0)
    try:
        classifier_source = create_activity_classifier(settings.activity).info()["source"]
    except Exception:
        classifier_source = "rule-based"

    return OverviewOut(
        cameras_total=len(cameras),
        cameras_running=len(running),
        people_count=people,
        crowd_level=crowd_level,
        fall_events_24h=event_stats.get("fall_events", 0),
        active_events_1h=active_stats.get("total_events", 0),
        processing_fps=round(fps, 2),
        system_healthy=True,
        classifier_source=classifier_source,
    )


@router.get("/activities", response_model=ActivitiesOut)
def activities(
    request: Request,
    hours: float = Query(24.0, gt=0.0, le=24.0 * 30),
) -> ActivitiesOut:
    settings = get_settings(request)
    repositories = get_repositories(request)
    distribution = repositories.activities.distribution(hours=hours)
    timeline = repositories.activities.timeline(limit=200)
    return ActivitiesOut(
        distribution=distribution,
        recent=[
            {
                "camera_id": row.camera_id,
                "track_id": row.track_id,
                "activity": row.activity,
                "confidence": row.confidence,
                "classifier": row.classifier,
                "started_at": row.started_at.isoformat() if row.started_at else None,
                "ended_at": row.ended_at.isoformat() if row.ended_at else None,
            }
            for row in timeline
        ],
        classifier=settings.activity.classifier,
    )


@router.get("/crowd", response_model=CrowdOut)
def crowd(request: Request, hours: float = Query(6.0, gt=0.0, le=24.0 * 7)) -> CrowdOut:
    settings = get_settings(request)
    repositories = get_repositories(request)
    manager = get_manager(request)

    current: dict = {"camera_id": None, "total_count": 0, "overall_level": "unknown", "zones": []}
    for camera_id in manager.running_cameras():
        latest = manager.get_processor(camera_id).latest_analysis()
        if latest is not None and latest.crowd is not None:
            current = latest.crowd.to_dict()
            break
    history = repositories.crowd.history(hours=hours, limit=300)
    return CrowdOut(
        current=current,
        history=[
            {
                "camera_id": row.camera_id,
                "timestamp": row.captured_at.isoformat() if row.captured_at else None,
                "total_count": row.total_count,
                "overall_level": row.overall_level,
                "zones": row.zones or [],
            }
            for row in reversed(history)
        ],
        thresholds=settings.crowd.density_levels,
    )


@router.get("/movement", response_model=MovementOut)
def movement(request: Request, camera_id: str | None = Query(None)) -> MovementOut:
    manager = get_manager(request)
    camera_ids = [camera_id] if camera_id else manager.running_cameras()
    cameras: list[dict] = []
    for cid in camera_ids:
        if not manager.is_running(cid):
            continue
        latest = manager.get_processor(cid).latest_analysis()
        if latest is None:
            continue
        cameras.append(
            {
                "camera_id": cid,
                "tracks": [
                    {
                        "track_id": t.track_id,
                        "activity": t.extra.get("activity", "unknown"),
                        "movement": t.extra.get("movement") or {},
                    }
                    for t in latest.tracks
                ],
            }
        )
    return MovementOut(cameras=cameras)


@router.get("/falls", response_model=FallsOut)
def falls(
    request: Request,
    hours: float = Query(24.0, gt=0.0, le=24.0 * 30),
    limit: int = Query(100, le=500),
) -> FallsOut:
    repositories = get_repositories(request)
    rows, total = repositories.events.list_events(event_type="fall_confirmed", limit=limit)
    suspected_rows, suspected_total = repositories.events.list_events(
        event_type="fall_suspected", limit=limit
    )
    all_rows = rows + suspected_rows
    events = [
        {
            "event_id": row.id,
            "event_type": row.event_type,
            "camera_id": row.camera_id,
            "track_id": row.track_id,
            "timestamp": row.occurred_at.isoformat() if row.occurred_at else "",
            "confidence": row.confidence,
            "severity": row.severity,
            "message": row.message,
            "metadata": row.event_metadata or {},
            "snapshot_path": row.snapshot_path,
        }
        for row in sorted(all_rows, key=lambda r: r.occurred_at or r.created_at, reverse=True)
    ]
    return FallsOut(
        events=[EventOut(**e) for e in events],  # type: ignore[arg-type]
        total=total + suspected_total,
        confirmed=total,
        suspected=suspected_total,
    )
