"""Event models: typed, validated events emitted by the analysis pipeline."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class EventType(str, Enum):
    PERSON_DETECTED = "person_detected"
    PERSON_ENTERED_ZONE = "person_entered_zone"
    PERSON_EXITED_ZONE = "person_exited_zone"
    FALL_SUSPECTED = "fall_suspected"
    FALL_CONFIRMED = "fall_confirmed"
    ACTIVITY_CHANGED = "activity_changed"
    UNUSUAL_MOVEMENT = "unusual_movement"
    SUDDEN_MOTION = "sudden_motion"
    PROLONGED_INACTIVITY = "prolonged_inactivity"
    UNEXPECTED_ACTIVITY_TRANSITION = "unexpected_activity_transition"
    CROWD_THRESHOLD_EXCEEDED = "crowd_threshold_exceeded"
    STREAM_DISCONNECTED = "stream_disconnected"
    STREAM_RECONNECTED = "stream_reconnected"


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


#: Default severity per event type (config can extend via cooldowns ordering,
#: but severity mapping is code-owned and documented).
DEFAULT_SEVERITY: dict[EventType, Severity] = {
    EventType.PERSON_DETECTED: Severity.INFO,
    EventType.PERSON_ENTERED_ZONE: Severity.INFO,
    EventType.PERSON_EXITED_ZONE: Severity.INFO,
    EventType.FALL_SUSPECTED: Severity.MEDIUM,
    EventType.FALL_CONFIRMED: Severity.CRITICAL,
    EventType.ACTIVITY_CHANGED: Severity.LOW,
    EventType.UNUSUAL_MOVEMENT: Severity.LOW,
    EventType.SUDDEN_MOTION: Severity.LOW,
    EventType.PROLONGED_INACTIVITY: Severity.LOW,
    EventType.UNEXPECTED_ACTIVITY_TRANSITION: Severity.LOW,
    EventType.CROWD_THRESHOLD_EXCEEDED: Severity.MEDIUM,
    EventType.STREAM_DISCONNECTED: Severity.HIGH,
    EventType.STREAM_RECONNECTED: Severity.INFO,
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Event(BaseModel):
    """A single analysis event.

    NOTE: anomalies are neutral observations. Labels such as
    ``unusual_movement`` describe *statistical* deviation of motion; they do
    not characterize a person's intent and must never be presented as such.
    """

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_type: EventType
    camera_id: str
    track_id: int | None = None
    timestamp: str = Field(default_factory=utc_now_iso)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    severity: Severity = Severity.INFO
    message: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    snapshot_path: str | None = None

    @field_validator("camera_id")
    @classmethod
    def _camera_required(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("camera_id must not be empty")
        return value

    def model_post_init(self, __context: Any) -> None:
        if self.severity is Severity.INFO and self.event_type in DEFAULT_SEVERITY:
            self.severity = DEFAULT_SEVERITY[self.event_type]
        if not self.message:
            self.message = default_message(self.event_type, self.track_id)

    def to_websocket_dict(self) -> dict[str, Any]:
        payload = self.model_dump()
        payload["event_type"] = self.event_type.value
        payload["severity"] = self.severity.value
        return payload


def default_message(event_type: EventType, track_id: int | None) -> str:
    subject = f"track {track_id}" if track_id is not None else "camera"
    messages: dict[EventType, str] = {
        EventType.PERSON_DETECTED: f"Person detected ({subject})",
        EventType.PERSON_ENTERED_ZONE: f"{subject} entered monitoring zone",
        EventType.PERSON_EXITED_ZONE: f"{subject} left monitoring zone",
        EventType.FALL_SUSPECTED: f"Fall suspected for {subject}; awaiting temporal confirmation",
        EventType.FALL_CONFIRMED: f"Fall confirmed for {subject} (temporal evidence)",
        EventType.ACTIVITY_CHANGED: f"Activity changed for {subject}",
        EventType.UNUSUAL_MOVEMENT: f"Statistically unusual movement pattern for {subject}",
        EventType.SUDDEN_MOTION: f"Sudden acceleration observed for {subject}",
        EventType.PROLONGED_INACTIVITY: f"Prolonged inactivity for {subject}",
        EventType.UNEXPECTED_ACTIVITY_TRANSITION: f"Unexpected activity transition for {subject}",
        EventType.CROWD_THRESHOLD_EXCEEDED: "Crowd threshold exceeded",
        EventType.STREAM_DISCONNECTED: "Video stream disconnected",
        EventType.STREAM_RECONNECTED: "Video stream reconnected",
    }
    return messages.get(event_type, f"{event_type.value} for {subject}")
