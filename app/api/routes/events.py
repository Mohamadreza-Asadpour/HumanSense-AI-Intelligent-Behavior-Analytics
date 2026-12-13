"""Events routes: listing, filtering, statistics."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from app.api.deps import get_bus, get_repositories
from app.api.schemas.schemas import EventListOut, EventOut, EventStatsOut
from app.events.models import Event

router = APIRouter(prefix="/api/v1/events", tags=["events"])


def _to_out(event: Event) -> EventOut:
    return EventOut(
        event_id=event.event_id,
        event_type=event.event_type.value,
        camera_id=event.camera_id,
        track_id=event.track_id,
        timestamp=event.timestamp,
        confidence=event.confidence,
        severity=event.severity.value,
        message=event.message,
        metadata=event.metadata,
        snapshot_path=event.snapshot_path,
    )


@router.get("", response_model=EventListOut)
def list_events(
    request: Request,
    camera_id: str | None = Query(None),
    event_type: str | None = Query(None),
    severity: str | None = Query(None),
    limit: int = Query(50, le=500),
    offset: int = Query(0, ge=0),
) -> EventListOut:
    repositories = get_repositories(request)
    rows, total = repositories.events.list_events(
        camera_id=camera_id,
        event_type=event_type,
        severity=severity,
        limit=limit,
        offset=offset,
    )
    events = [
        EventOut(
            event_id=row.id,
            event_type=row.event_type,
            camera_id=row.camera_id,
            track_id=row.track_id,
            timestamp=row.occurred_at.isoformat() if row.occurred_at else "",
            confidence=row.confidence,
            severity=row.severity,
            message=row.message,
            metadata=row.event_metadata or {},
            snapshot_path=row.snapshot_path,
        )
        for row in rows
    ]
    return EventListOut(events=events, total=total, limit=limit, offset=offset)


@router.get("/statistics", response_model=EventStatsOut)
def event_statistics(request: Request, hours: float = Query(24.0, gt=0.0, le=24 * 30)) -> EventStatsOut:
    repositories = get_repositories(request)
    stats = repositories.events.statistics(hours=hours)
    return EventStatsOut(**stats)


@router.get("/{event_id}", response_model=EventOut)
def get_event(request: Request, event_id: str) -> EventOut:
    repositories = get_repositories(request)
    row = repositories.events.get(event_id)
    if row is not None:
        return EventOut(
            event_id=row.id,
            event_type=row.event_type,
            camera_id=row.camera_id,
            track_id=row.track_id,
            timestamp=row.occurred_at.isoformat() if row.occurred_at else "",
            confidence=row.confidence,
            severity=row.severity,
            message=row.message,
            metadata=row.event_metadata or {},
            snapshot_path=row.snapshot_path,
        )
    # Fall back to the in-memory bus buffer (event may predate persistence).
    for event in get_bus(request).recent(limit=500):
        if event.event_id == event_id:
            return _to_out(event)
    raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found")
