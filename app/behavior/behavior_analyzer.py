"""Behavior analysis facade: fall detection + anomaly detection per track.

The pipeline calls :meth:`BehaviorAnalyzer.analyze_track` once per tracked
person per frame and receives any behavior events that should flow into the
event engine.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.analytics.movement_analyzer import MovementAnalyzer, MovementStats
from app.behavior.anomaly_detector import AnomalyDetector, AnomalySignal
from app.behavior.fall_detector import EVENT_CONFIRMED, EVENT_SUSPECTED, FallAssessment, FallDetector
from app.core.config import AnomalyConfig, FallConfig
from app.core.logging import get_logger
from app.pose.landmarks import PersonPose
from app.tracking.track_manager import TrackedPerson

logger = get_logger("behavior")


@dataclass
class BehaviorAssessment:
    """Combined behavior analysis result for one track in one frame."""

    fall: FallAssessment | None
    anomalies: list[AnomalySignal]
    movement: MovementStats

    @property
    def event_types(self) -> list[str]:
        events: list[str] = []
        if self.fall is not None and self.fall.event_type:
            events.append(self.fall.event_type)
        events.extend(signal.label for signal in self.anomalies)
        return events

    def to_dict(self) -> dict:
        return {
            "fall": self.fall.to_dict() if self.fall else None,
            "anomalies": [s.to_dict() for s in self.anomalies],
            "movement": self.movement.to_dict(),
            "event_types": self.event_types,
        }


class BehaviorAnalyzer:
    """Per-stream behavior analysis bundle."""

    def __init__(
        self,
        fall_config: FallConfig,
        anomaly_config: AnomalyConfig,
    ) -> None:
        self.fall_detector = FallDetector(fall_config)
        self.anomaly_detector = AnomalyDetector(anomaly_config, enabled=anomaly_config.enabled)
        self.movement_analyzer = MovementAnalyzer()

    def analyze_track(
        self,
        track: TrackedPerson,
        pose: PersonPose | None,
        current_activity: str,
        frame_id: int,
        timestamp: float,
        frame_width: int,
        frame_height: int,
        zones: list[str] | None = None,
    ) -> BehaviorAssessment:
        movement = self.movement_analyzer.update(
            track, frame_width, frame_height, zones=zones, timestamp=timestamp
        )
        previous = movement.previous_activity

        fall = None
        if self.fall_detector is not None:
            fall = self.fall_detector.update(track, pose, frame_id, timestamp, frame_height)

        anomalies = self.anomaly_detector.evaluate(track, movement, current_activity, timestamp)

        # Remember the current label as the transition source for next frame.
        self.movement_analyzer.note_activity(track.track_id, current_activity)

        return BehaviorAssessment(fall=fall, anomalies=anomalies, movement=movement)

    def forget_track(self, track_id: int) -> None:
        self.fall_detector.forget(track_id)
        self.anomaly_detector.forget(track_id)
        self.movement_analyzer.forget(track_id)

    @staticmethod
    def event_type_from_fall(assessment: FallAssessment) -> str | None:
        if assessment.event_type == EVENT_CONFIRMED:
            return EVENT_CONFIRMED
        if assessment.event_type == EVENT_SUSPECTED:
            return EVENT_SUSPECTED
        return None
