"""Persistence bridge: writes pipeline outputs to the database.

Runs inside the processing thread; all writes are best-effort and non-fatal —
an analytics hiccup must never stop video analysis.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timezone

from app.crowd.density_analyzer import CrowdSnapshot
from app.database.repositories.analytics_repository import Repositories
from app.events.models import Event
from app.tracking.track_manager import TrackedPerson

logger = logging.getLogger("humansense.persistence")


class PipelinePersistence:
    """Bundle of write helpers used by :class:`app.processing.pipeline.FramePipeline`."""

    def __init__(self, repositories: Repositories) -> None:
        self._repos = repositories

    def persist_event(self, event: Event, session_id: str | None = None) -> None:
        self._repos.events.insert_event(event, session_id=session_id)

    def persist_detections(
        self,
        camera_id: str,
        frame_id: int,
        timestamp: float,
        tracks: Sequence[TrackedPerson],
        session_id: str | None = None,
    ) -> None:
        captured_at = datetime.fromtimestamp(timestamp, tz=timezone.utc)
        for track in tracks:
            self._repos.detections.insert_sample(
                camera_id=camera_id,
                frame_id=frame_id,
                track_id=track.track_id,
                timestamp=captured_at,
                bbox=[round(v, 1) for v in track.bbox],
                confidence=round(track.confidence, 3),
                session_id=session_id,
            )

    def persist_activity(
        self,
        *,
        camera_id: str,
        track_id: int,
        activity: str,
        confidence: float,
        classifier: str,
        started_at: datetime,
        ended_at: datetime | None = None,
        session_id: str | None = None,
    ) -> None:
        self._repos.activities.record(
            camera_id=camera_id,
            track_id=track_id,
            activity=activity,
            confidence=round(confidence, 3),
            classifier=classifier,
            started_at=started_at,
            ended_at=ended_at or datetime.now(timezone.utc),
            session_id=session_id,
        )

    def persist_crowd(
        self,
        *,
        camera_id: str,
        captured_at: datetime,
        snapshot: CrowdSnapshot,
        session_id: str | None = None,
    ) -> None:
        self._repos.crowd.insert_snapshot(
            camera_id=camera_id,
            captured_at=captured_at,
            total_count=snapshot.total_count,
            overall_level=snapshot.overall_level,
            zones=[z.to_dict() for z in snapshot.zones],
            session_id=session_id,
        )

    def persist_track_summary(
        self,
        *,
        camera_id: str,
        track: TrackedPerson,
        activity_summary: dict,
        movement_summary: dict,
        session_id: str | None = None,
    ) -> None:
        self._repos.tracks.record_track(
            camera_id=camera_id,
            track_id=track.track_id,
            first_seen=datetime.fromtimestamp(track.first_seen, tz=timezone.utc),
            last_seen=datetime.fromtimestamp(track.last_seen, tz=timezone.utc),
            frames_tracked=track.frames_tracked,
            activity_summary=activity_summary,
            movement_summary=movement_summary,
            session_id=session_id,
        )

    def record_metric(self, *, scope: str, scope_id: str, metric_key: str, value: dict) -> None:
        try:
            self._repos.analytics.record(scope=scope, scope_id=scope_id, metric_key=metric_key, value=value)
        except Exception:
            logger.exception("Failed recording metric %s", metric_key)
