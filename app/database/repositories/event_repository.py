"""Event persistence repository with filtering, pagination and statistics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select

from app.database.models import BehaviorEventModel
from app.events.models import Event, Severity


class EventRepository:
    """CRUD + queries for behavior events."""

    def __init__(self, db: Any) -> None:
        self._db = db

    def insert_event(self, event: Event, session_id: str | None = None) -> BehaviorEventModel:
        with self._db.session() as session:
            model = BehaviorEventModel(
                id=event.event_id,
                event_type=event.event_type.value,
                severity=event.severity.value,
                camera_id=event.camera_id,
                track_id=event.track_id,
                session_id=session_id,
                occurred_at=_parse_timestamp(event.timestamp),
                confidence=event.confidence,
                message=event.message,
                event_metadata=event.metadata,
                snapshot_path=event.snapshot_path,
            )
            session.add(model)
            return model

    def list_events(
        self,
        *,
        camera_id: str | None = None,
        event_type: str | None = None,
        severity: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[BehaviorEventModel], int]:
        """Return (events, total_matching) with newest first."""
        with self._db.session() as session:
            query = select(BehaviorEventModel)
            filters = []
            if camera_id:
                filters.append(BehaviorEventModel.camera_id == camera_id)
            if event_type:
                filters.append(BehaviorEventModel.event_type == event_type)
            if severity:
                filters.append(BehaviorEventModel.severity == severity)
            if since:
                filters.append(BehaviorEventModel.occurred_at >= since)
            if until:
                filters.append(BehaviorEventModel.occurred_at <= until)
            if filters:
                query = query.where(*filters)
            total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
            rows = session.scalars(
                query.order_by(BehaviorEventModel.occurred_at.desc()).limit(min(limit, 500)).offset(offset)
            ).all()
            return list(rows), int(total)

    def get(self, event_id: str) -> BehaviorEventModel | None:
        with self._db.session() as session:
            return session.get(BehaviorEventModel, event_id)

    def statistics(self, hours: float = 24.0) -> dict[str, Any]:
        """Aggregated event statistics for the analytics endpoints."""
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        with self._db.session() as session:
            base = select(BehaviorEventModel).where(BehaviorEventModel.occurred_at >= since)
            total = session.scalar(select(func.count()).select_from(base.subquery())) or 0

            by_type_rows = session.execute(
                select(
                    BehaviorEventModel.event_type,
                    func.count().label("count"),
                )
                .where(BehaviorEventModel.occurred_at >= since)
                .group_by(BehaviorEventModel.event_type)
            ).all()
            by_severity_rows = session.execute(
                select(
                    BehaviorEventModel.severity,
                    func.count().label("count"),
                )
                .where(BehaviorEventModel.occurred_at >= since)
                .group_by(BehaviorEventModel.severity)
            ).all()
            falls = (
                session.scalar(
                    select(func.count()).select_from(
                        base.where(
                            BehaviorEventModel.event_type.in_(["fall_confirmed", "fall_suspected"])
                        ).subquery()
                    )
                )
                or 0
            )
        return {
            "window_hours": hours,
            "total_events": int(total),
            "fall_events": int(falls),
            "by_type": {row.event_type: int(row.count) for row in by_type_rows},
            "by_severity": {row.severity: int(row.count) for row in by_severity_rows},
        }


def _parse_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        parsed = datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def severity_rank(severity: str) -> int:
    order = {s.value: i for i, s in enumerate(Severity)}
    return order.get(severity, 0)
