"""Pydantic request/response schemas for the HumanSense AI API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------- #
# Cameras
# --------------------------------------------------------------------------- #
class CameraCreate(BaseModel):
    id: str = Field(
        default="",
        description="Camera id. Auto-generated (cam_<uuid8>) when empty.",
        max_length=64,
    )
    name: str = Field(default="", max_length=120)
    source: str = Field(description="rtsp:// URL, device index ('0') or file path")
    target_fps: float = Field(default=10.0, gt=0.0, le=60.0)
    enabled: bool = True
    config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        value = value.strip()
        if value and not value.replace("_", "").replace("-", "").isalnum():
            raise ValueError("camera id may contain only letters, digits, '-', '_'")
        return value


class CameraUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    enabled: bool | None = None
    target_fps: float | None = Field(default=None, gt=0.0, le=60.0)
    config: dict[str, Any] | None = None


class CameraOut(BaseModel):
    id: str
    name: str
    source: str
    source_type: str
    enabled: bool
    target_fps: float
    created_at: datetime | None = None
    running: bool = False
    status: dict[str, Any] | None = None


class CameraListOut(BaseModel):
    cameras: list[CameraOut]
    total: int


class ActionOut(BaseModel):
    ok: bool
    camera_id: str
    action: str
    message: str = ""


# --------------------------------------------------------------------------- #
# Videos
# --------------------------------------------------------------------------- #
class VideoOut(BaseModel):
    id: str
    original_name: str
    size_bytes: int
    width: int
    height: int
    fps: float
    duration_seconds: float
    status: str
    error: str | None = None
    created_at: datetime | None = None


class VideoListOut(BaseModel):
    videos: list[VideoOut]
    total: int


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #
class EventOut(BaseModel):
    event_id: str
    event_type: str
    camera_id: str
    track_id: int | None
    timestamp: str
    confidence: float
    severity: str
    message: str
    metadata: dict[str, Any]
    snapshot_path: str | None


class EventListOut(BaseModel):
    events: list[EventOut]
    total: int
    limit: int
    offset: int


class EventStatsOut(BaseModel):
    window_hours: float
    total_events: int
    fall_events: int
    by_type: dict[str, int]
    by_severity: dict[str, int]


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
class DetectionConfigIn(BaseModel):
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    iou_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class DetectionStatusOut(BaseModel):
    model: str
    backend_available: bool
    device: str
    confidence: float
    iou_threshold: float
    image_size: int
    tracker: str
    pose_backend: str
    activity_classifier: str
    activity_classifier_source: str
    loaded_models: list[dict[str, Any]]


# --------------------------------------------------------------------------- #
# Analytics
# --------------------------------------------------------------------------- #
class OverviewOut(BaseModel):
    cameras_total: int
    cameras_running: int
    people_count: int
    crowd_level: str
    fall_events_24h: int
    active_events_1h: int
    processing_fps: float
    system_healthy: bool
    classifier_source: str


class ActivitiesOut(BaseModel):
    distribution: dict[str, int]
    recent: list[dict[str, Any]]
    classifier: str


class CrowdOut(BaseModel):
    current: dict[str, Any]
    history: list[dict[str, Any]]
    thresholds: dict[str, int]
    note: str = "Bounding-box based approximation, not a calibrated physical density."


class MovementOut(BaseModel):
    cameras: list[dict[str, Any]]
    note: str = "Speeds are frame-normalized units per second; real-world units require camera calibration."


class FallsOut(BaseModel):
    events: list[EventOut]
    total: int
    confirmed: int
    suspected: int


# --------------------------------------------------------------------------- #
# System
# --------------------------------------------------------------------------- #
class HealthOut(BaseModel):
    status: str
    version: str
    environment: str


class SystemStatusOut(BaseModel):
    status: str
    version: str
    environment: str
    database: str
    cameras_running: int
    cameras_total: int
    uptime_seconds: float


class SystemMetricsOut(BaseModel):
    processing_fps: float
    people_count: int
    frames_processed: int
    frames_dropped: int
    latency_ms: dict[str, float]
    models: dict[str, Any]
    cameras: list[dict[str, Any]]


class ApiError(BaseModel):
    code: str
    message: str
    details: Any = None
