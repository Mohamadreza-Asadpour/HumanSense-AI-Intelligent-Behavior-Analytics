"""SQLAlchemy 2.0 ORM models.

Privacy by design: no facial embeddings, no biometric identity data, no
re-identifiable person records. Track ids are session-scoped integers.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all HumanSense AI tables."""


def new_uuid() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


class CameraModel(Base):
    """A configured camera / video source."""

    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), default="")
    source: Mapped[str] = mapped_column(Text)  # rtsp://..., file path, or device index
    source_type: Mapped[str] = mapped_column(String(16), default="file")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    target_fps: Mapped[float] = mapped_column(Float, default=10.0)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    sessions: Mapped[list[ProcessingSessionModel]] = relationship(
        back_populates="camera", foreign_keys="ProcessingSessionModel.camera_id"
    )


class VideoModel(Base):
    """An uploaded video file."""

    __tablename__ = "videos"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    original_name: Mapped[str] = mapped_column(String(255))
    stored_name: Mapped[str] = mapped_column(String(255))
    path: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    fps: Mapped[float] = mapped_column(Float, default=0.0)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(16), default="uploaded")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    sessions: Mapped[list[ProcessingSessionModel]] = relationship(
        back_populates="video", foreign_keys="ProcessingSessionModel.video_id"
    )


class ProcessingSessionModel(Base):
    """One processing run of a camera stream or video."""

    __tablename__ = "processing_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    camera_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True
    )
    video_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("videos.id", ondelete="SET NULL"), nullable=True
    )
    source_type: Mapped[str] = mapped_column(String(16), default="camera")
    status: Mapped[str] = mapped_column(String(16), default="running")  # running|completed|failed|stopped
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    frames_processed: Mapped[int] = mapped_column(Integer, default=0)
    config_snapshot: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    camera: Mapped[CameraModel | None] = relationship(back_populates="sessions", foreign_keys=[camera_id])
    video: Mapped[VideoModel | None] = relationship(back_populates="sessions", foreign_keys=[video_id])


class PersonTrackModel(Base):
    """Summary of one tracked person within a processing session.

    Deliberately coarse: no embeddings, no images of the face, no identity.
    """

    __tablename__ = "person_tracks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    session_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("processing_sessions.id", ondelete="CASCADE"), nullable=True
    )
    camera_id: Mapped[str] = mapped_column(String(64))
    track_id: Mapped[int] = mapped_column(Integer)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    frames_tracked: Mapped[int] = mapped_column(Integer, default=0)
    activity_summary: Mapped[dict] = mapped_column(JSON, default=dict)
    movement_summary: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    __table_args__ = (
        Index("ix_person_tracks_camera_time", "camera_id", "last_seen_at"),
        Index("ix_person_tracks_session", "session_id"),
    )


class DetectionModel(Base):
    """Sampled person detections (every Nth frame) for review and QA."""

    __tablename__ = "detections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    session_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("processing_sessions.id", ondelete="CASCADE"), nullable=True
    )
    camera_id: Mapped[str] = mapped_column(String(64))
    frame_id: Mapped[int] = mapped_column(Integer)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    bbox: Mapped[list] = mapped_column(JSON, default=list)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    class_name: Mapped[str] = mapped_column(String(32), default="person")

    __table_args__ = (Index("ix_detections_camera_time", "camera_id", "timestamp"),)


class ActivityRecordModel(Base):
    """A temporal activity classification for one tracked person."""

    __tablename__ = "activity_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    session_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("processing_sessions.id", ondelete="CASCADE"), nullable=True
    )
    camera_id: Mapped[str] = mapped_column(String(64))
    track_id: Mapped[int] = mapped_column(Integer)
    activity: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    classifier: Mapped[str] = mapped_column(String(16), default="rule-based")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_activity_camera_time", "camera_id", "started_at"),
        Index("ix_activity_activity", "activity"),
    )


class BehaviorEventModel(Base):
    """Persisted analysis event (falls, anomalies, zone transitions...)."""

    __tablename__ = "behavior_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    event_type: Mapped[str] = mapped_column(String(48))
    severity: Mapped[str] = mapped_column(String(16), default="info")
    camera_id: Mapped[str] = mapped_column(String(64))
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    session_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("processing_sessions.id", ondelete="SET NULL"), nullable=True
    )
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    message: Mapped[str] = mapped_column(Text, default="")
    event_metadata: Mapped[dict] = mapped_column(JSON, default=dict)
    snapshot_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    __table_args__ = (
        Index("ix_events_camera_time", "camera_id", "occurred_at"),
        Index("ix_events_type_time", "event_type", "occurred_at"),
        Index("ix_events_severity", "severity"),
    )


class CrowdSnapshotModel(Base):
    """Periodic crowd density snapshot for charts and reports."""

    __tablename__ = "crowd_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    camera_id: Mapped[str] = mapped_column(String(64))
    session_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("processing_sessions.id", ondelete="CASCADE"), nullable=True
    )
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    total_count: Mapped[int] = mapped_column(Integer, default=0)
    overall_level: Mapped[str] = mapped_column(String(16), default="low")
    zones: Mapped[list] = mapped_column(JSON, default=list)

    __table_args__ = (Index("ix_crowd_camera_time", "camera_id", "captured_at"),)


class AnalyticsRecordModel(Base):
    """Generic analytics time-series (fps, latency, per-minute aggregates)."""

    __tablename__ = "analytics_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    scope: Mapped[str] = mapped_column(String(16))  # camera | session | system
    scope_id: Mapped[str] = mapped_column(String(64))
    metric_key: Mapped[str] = mapped_column(String(64))
    value: Mapped[dict] = mapped_column(JSON, default=dict)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    __table_args__ = (
        Index("ix_analytics_scope_metric_time", "scope", "scope_id", "metric_key", "recorded_at"),
    )
