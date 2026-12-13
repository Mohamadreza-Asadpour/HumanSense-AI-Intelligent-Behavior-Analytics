"""Analytics persistence: sessions, activity records, crowd snapshots,
person-track summaries and generic analytics time-series."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select

from app.database.models import (
    ActivityRecordModel,
    AnalyticsRecordModel,
    CrowdSnapshotModel,
    DetectionModel,
    PersonTrackModel,
    ProcessingSessionModel,
)
from app.database.repositories.event_repository import EventRepository
from app.database.repositories.media_repository import CameraRepository, VideoRepository


class SessionRepository:
    def __init__(self, db: Any) -> None:
        self._db = db

    def start_session(
        self,
        *,
        camera_id: str | None,
        video_id: str | None,
        source_type: str,
        config_snapshot: dict,
    ) -> ProcessingSessionModel:
        with self._db.session() as session:
            model = ProcessingSessionModel(
                camera_id=camera_id,
                video_id=video_id,
                source_type=source_type,
                status="running",
                config_snapshot=config_snapshot,
            )
            session.add(model)
            session.flush()
            session.refresh(model)
            return model

    def finish_session(
        self,
        session_id: str,
        status: str,
        frames_processed: int,
        error: str | None = None,
    ) -> ProcessingSessionModel | None:
        with self._db.session() as session:
            model = session.get(ProcessingSessionModel, session_id)
            if model is None:
                return None
            model.status = status
            model.ended_at = datetime.now(timezone.utc)
            model.frames_processed = frames_processed
            model.error = error
            session.flush()
            session.refresh(model)
            return model

    def get(self, session_id: str) -> ProcessingSessionModel | None:
        with self._db.session() as session:
            return session.get(ProcessingSessionModel, session_id)

    def list_recent(self, limit: int = 20) -> list[ProcessingSessionModel]:
        with self._db.session() as session:
            return list(
                session.scalars(
                    select(ProcessingSessionModel)
                    .order_by(ProcessingSessionModel.started_at.desc())
                    .limit(limit)
                ).all()
            )


class ActivityRepository:
    def __init__(self, db: Any) -> None:
        self._db = db

    def record(
        self,
        *,
        camera_id: str,
        track_id: int,
        activity: str,
        confidence: float,
        classifier: str,
        started_at: datetime,
        ended_at: datetime | None,
        session_id: str | None = None,
    ) -> ActivityRecordModel:
        with self._db.session() as session:
            model = ActivityRecordModel(
                camera_id=camera_id,
                track_id=track_id,
                activity=activity,
                confidence=confidence,
                classifier=classifier,
                started_at=started_at,
                ended_at=ended_at,
                session_id=session_id,
            )
            session.add(model)
            session.flush()
            session.refresh(model)
            return model

    def distribution(self, hours: float = 24.0) -> dict[str, int]:
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        with self._db.session() as session:
            rows = session.execute(
                select(ActivityRecordModel.activity, func.count())
                .where(ActivityRecordModel.started_at >= since)
                .group_by(ActivityRecordModel.activity)
            ).all()
            return {row[0]: int(row[1]) for row in rows}

    def timeline(self, camera_id: str | None = None, limit: int = 300) -> list[ActivityRecordModel]:
        with self._db.session() as session:
            query = select(ActivityRecordModel)
            if camera_id:
                query = query.where(ActivityRecordModel.camera_id == camera_id)
            rows = session.scalars(query.order_by(ActivityRecordModel.started_at.desc()).limit(limit)).all()
            return list(rows)


class CrowdRepository:
    def __init__(self, db: Any) -> None:
        self._db = db

    def insert_snapshot(
        self,
        *,
        camera_id: str,
        captured_at: datetime,
        total_count: int,
        overall_level: str,
        zones: list[dict],
        session_id: str | None = None,
    ) -> CrowdSnapshotModel:
        with self._db.session() as session:
            model = CrowdSnapshotModel(
                camera_id=camera_id,
                captured_at=captured_at,
                total_count=total_count,
                overall_level=overall_level,
                zones=zones,
                session_id=session_id,
            )
            session.add(model)
            return model

    def history(self, camera_id: str | None = None, hours: float = 24.0, limit: int = 500):
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        with self._db.session() as session:
            query = select(CrowdSnapshotModel).where(CrowdSnapshotModel.captured_at >= since)
            if camera_id:
                query = query.where(CrowdSnapshotModel.camera_id == camera_id)
            rows = session.scalars(query.order_by(CrowdSnapshotModel.captured_at.desc()).limit(limit)).all()
            return list(rows)


class TrackRepository:
    def __init__(self, db: Any) -> None:
        self._db = db

    def record_track(
        self,
        *,
        camera_id: str,
        track_id: int,
        first_seen: datetime,
        last_seen: datetime,
        frames_tracked: int,
        activity_summary: dict,
        movement_summary: dict,
        session_id: str | None = None,
    ) -> PersonTrackModel:
        with self._db.session() as session:
            model = PersonTrackModel(
                camera_id=camera_id,
                track_id=track_id,
                first_seen_at=first_seen,
                last_seen_at=last_seen,
                frames_tracked=frames_tracked,
                activity_summary=activity_summary,
                movement_summary=movement_summary,
                session_id=session_id,
            )
            session.add(model)
            return model


class DetectionRepository:
    def __init__(self, db: Any) -> None:
        self._db = db

    def insert_sample(
        self,
        *,
        camera_id: str,
        frame_id: int,
        track_id: int | None,
        timestamp: datetime,
        bbox: list[float],
        confidence: float,
        class_name: str = "person",
        session_id: str | None = None,
    ) -> None:
        with self._db.session() as session:
            session.add(
                DetectionModel(
                    camera_id=camera_id,
                    frame_id=frame_id,
                    track_id=track_id,
                    timestamp=timestamp,
                    bbox=bbox,
                    confidence=confidence,
                    class_name=class_name,
                    session_id=session_id,
                )
            )

    def count_for_camera(self, camera_id: str, hours: float = 24.0) -> int:
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        with self._db.session() as session:
            return int(
                session.scalar(
                    select(func.count())
                    .select_from(DetectionModel)
                    .where(
                        DetectionModel.camera_id == camera_id,
                        DetectionModel.timestamp >= since,
                    )
                )
                or 0
            )


class AnalyticsRepository:
    def __init__(self, db: Any) -> None:
        self._db = db

    def record(self, *, scope: str, scope_id: str, metric_key: str, value: dict) -> None:
        with self._db.session() as session:
            session.add(
                AnalyticsRecordModel(scope=scope, scope_id=scope_id, metric_key=metric_key, value=value)
            )

    def latest(self, scope: str, scope_id: str, metric_key: str) -> AnalyticsRecordModel | None:
        with self._db.session() as session:
            return session.scalars(
                select(AnalyticsRecordModel)
                .where(
                    AnalyticsRecordModel.scope == scope,
                    AnalyticsRecordModel.scope_id == scope_id,
                    AnalyticsRecordModel.metric_key == metric_key,
                )
                .order_by(AnalyticsRecordModel.recorded_at.desc())
                .limit(1)
            ).first()


class Repositories:
    """Bundle of repositories sharing one Database instance."""

    def __init__(self, db: Any) -> None:
        self.db = db
        self.events = EventRepository(db)
        self.cameras = CameraRepository(db)
        self.videos = VideoRepository(db)
        self.sessions = SessionRepository(db)
        self.activities = ActivityRepository(db)
        self.crowd = CrowdRepository(db)
        self.tracks = TrackRepository(db)
        self.detections = DetectionRepository(db)
        self.analytics = AnalyticsRepository(db)
