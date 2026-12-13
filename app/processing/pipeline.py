"""Frame analysis pipeline: detection -> tracking -> pose -> activity ->
behavior -> crowd -> events -> persistence sampling.

One :class:`FramePipeline` instance belongs to one camera stream and is only
ever invoked from that stream's processing thread (never from API request
handlers), so it needs no internal locking.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.activity.classifier import UNKNOWN_LABEL, ActivityPrediction, BaseActivityClassifier
from app.activity.feature_extractor import PoseFeatureExtractor
from app.activity.sequence_builder import ActivityLabelTracker, SequenceBuilder
from app.analytics.movement_analyzer import MovementAnalyzer
from app.behavior.behavior_analyzer import BehaviorAnalyzer
from app.core.config import AppConfig
from app.crowd.density_analyzer import CrowdDensityAnalyzer, CrowdSnapshot
from app.detection.detector import BaseDetector, DetectionResult
from app.events.event_bus import EventBus
from app.events.event_engine import EventEngine
from app.events.models import Event, EventType
from app.pose.landmarks import PersonPose
from app.pose.pose_estimator import BasePoseEstimator, PoseEstimationResult
from app.processing.annotation import annotate_frame, save_snapshot
from app.tracking.track_manager import TrackedPerson, TrackManager
from app.tracking.tracker import BaseTracker

logger = logging.getLogger("humansense.pipeline")

# Persistence sampling rates (analysis frames) — keeps the DB small.
DETECTION_SAMPLE_EVERY = 150
CROWD_SNAPSHOT_INTERVAL_S = 10.0


@dataclass
class FrameAnalysis:
    """Everything produced by analyzing one frame."""

    camera_id: str
    frame_id: int
    timestamp: float
    detections: DetectionResult
    tracks: list[TrackedPerson]
    poses: list[PersonPose]
    activities: dict[int, ActivityPrediction]
    fall_states: dict[int, str]
    crowd: CrowdSnapshot | None
    events: list[Event]
    annotated_frame: np.ndarray | None = None
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "people_count": len(self.tracks),
            "detections": self.detections.to_dict(),
            "tracks": [t.to_dict() for t in self.tracks],
            "activities": {str(tid): pred.to_dict() for tid, pred in self.activities.items()},
            "fall_states": {str(k): v for k, v in self.fall_states.items()},
            "crowd": self.crowd.to_dict() if self.crowd else None,
            "events": [e.to_websocket_dict() for e in self.events],
            "metrics": {k: round(v, 2) for k, v in self.metrics.items()},
        }


class FramePipeline:
    """Stateful per-camera analysis pipeline."""

    def __init__(
        self,
        camera_id: str,
        settings: AppConfig,
        bus: EventBus,
        detector: BaseDetector,
        tracker: BaseTracker,
        pose_estimator: BasePoseEstimator,
        activity_classifier: BaseActivityClassifier,
        persistence: Any | None = None,  # PipelinePersistence bundle
        session_id: str | None = None,
        source_type: str = "camera",
    ) -> None:
        self.camera_id = camera_id
        self.settings = settings
        self.session_id = session_id
        self.source_type = source_type
        self.detector = detector
        self.pose_estimator = pose_estimator

        self.track_manager = TrackManager(settings.tracking, tracker=tracker)
        self.feature_extractor = PoseFeatureExtractor()
        self.sequence_builder = SequenceBuilder(
            settings.activity.sequence_length, settings.activity.sequence_stride
        )
        self.label_tracker = ActivityLabelTracker(settings.activity.smoothing_window)
        self.activity_classifier = activity_classifier
        self.behavior_analyzer = BehaviorAnalyzer(settings.fall, settings.anomaly)
        self.movement_analyzer = MovementAnalyzer()
        self.crowd_analyzer = CrowdDensityAnalyzer(settings.crowd, camera_id)
        self.event_engine = EventEngine(
            camera_id=camera_id,
            config=settings.events,
            bus=bus,
            snapshot_hook=self._snapshot_hook if settings.processing.save_snapshots else None,
            persistence_sink=(persistence.persist_event if persistence else None),
            snapshot_event_types=settings.processing.snapshot_event_types,
        )
        self._persistence = persistence
        self._zones = self.crowd_analyzer.zone_manager
        self._last_crowd_persist = 0.0
        self._frame_count = 0
        # Latency EMA (ms)
        self._latency = {"detection": 0.0, "pose": 0.0, "activity": 0.0, "total": 0.0}

    # ------------------------------------------------------------------ #
    def process_frame(self, frame_data: np.ndarray, frame_id: int, timestamp: float) -> FrameAnalysis:
        total_start = time.perf_counter()
        height, width = frame_data.shape[:2]

        # 1) Detection
        detection_start = time.perf_counter()
        detection_result = self.detector.detect(frame_data)
        detection_ms = (time.perf_counter() - detection_start) * 1000.0

        # 2) Tracking
        tracks = self.track_manager.update(detection_result.detections, frame_id, timestamp)
        tracked_boxes = [(t.bbox, t.track_id) for t in tracks]

        # 3) Pose estimation (skipped entirely when nobody is detected)
        pose_start = time.perf_counter()
        if tracks:
            pose_result = self.pose_estimator.estimate(frame_data, tracked_boxes)
        else:
            pose_result = PoseEstimationResult(backend=self.pose_estimator.backend)  # type: ignore[attr-defined]  # dynamic ML/ORM boundary
        pose_ms = (time.perf_counter() - pose_start) * 1000.0
        pose_by_track = {p.track_id: p for p in pose_result.poses if p.track_id >= 0}

        # 4) Per-track analysis (activity + behavior)
        activity_start = time.perf_counter()
        activities: dict[int, ActivityPrediction] = {}
        fall_states: dict[int, str] = {}
        events: list[Event] = []

        for track in tracks:
            pose = pose_by_track.get(track.track_id)
            zones_now = [z.id for z in self._zones.zones_for_point(*track.center)]
            assessment = self.behavior_analyzer.analyze_track(
                track,
                pose,
                track.extra.get("activity", UNKNOWN_LABEL),
                frame_id,
                timestamp,
                width,
                height,
                zones=zones_now,
            )
            movement = assessment.movement
            fall_states[track.track_id] = assessment.fall.state.value if assessment.fall else "normal"
            track.extra["fall_state"] = assessment.fall.state.value if assessment.fall else "normal"

            # Activity sequence update
            label, prediction = self._update_activity(track, pose, width, height, timestamp)
            activities[track.track_id] = prediction
            track.extra["activity"] = label

            # Activity transition -> event
            previous = movement.previous_activity
            if previous and label != previous and label != UNKNOWN_LABEL:
                event = self.event_engine.emit(
                    EventType.ACTIVITY_CHANGED,
                    track_id=track.track_id,
                    confidence=prediction.confidence,
                    metadata={"from": previous, "to": label, "classifier": self.activity_classifier.source},
                )
                if event:
                    events.append(event)
                self._persist_activity_transition(track, previous, label, prediction, timestamp)

            # Fall / anomaly events
            if assessment.fall is not None and assessment.fall.event_type:
                event = self.event_engine.emit(
                    EventType(assessment.fall.event_type),
                    track_id=track.track_id,
                    confidence=max(assessment.fall.suspicion_score, self.settings.fall.min_confidence),
                    metadata={
                        "signals": assessment.fall.signals,
                        "state": assessment.fall.state.value,
                        "reason": assessment.fall.reason,
                    },
                )
                if event:
                    events.append(event)
            for signal in assessment.anomalies:
                event = self.event_engine.emit(
                    EventType(signal.label),
                    track_id=track.track_id,
                    confidence=signal.score,
                    metadata={"detector": signal.detector, "evidence": signal.evidence},
                )
                if event:
                    events.append(event)

            # Zone transitions
            events.extend(self._zone_events(track, zones_now))

            # New person event (first frame of a track)
            if track.frames_tracked == 1:
                event = self.event_engine.emit(
                    EventType.PERSON_DETECTED,
                    track_id=track.track_id,
                    confidence=track.confidence,
                )
                if event:
                    events.append(event)

            # Persist track summary when a track expires
            self._persist_expired_tracks(width, height)

        activity_ms = (time.perf_counter() - activity_start) * 1000.0

        # 5) Crowd analysis
        crowd = self.crowd_analyzer.analyze(tracks, timestamp)
        exceeded_scope = self.crowd_analyzer.threshold_exceeded(crowd)
        if exceeded_scope:
            event = self.event_engine.emit(
                EventType.CROWD_THRESHOLD_EXCEEDED,
                confidence=1.0,
                metadata={"scope": exceeded_scope, "count": crowd.total_count, "level": crowd.overall_level},
            )
            if event:
                events.append(event)
        self._maybe_persist_crowd(crowd, timestamp)

        # 6) Sampled detection persistence
        self._frame_count += 1
        if self._persistence and self._frame_count % DETECTION_SAMPLE_EVERY == 1:
            self._persistence.persist_detections(self.camera_id, frame_id, timestamp, tracks, self.session_id)

        # 7) Annotated frame for the live view
        zone_overlays = [(z.id, [[p[0], p[1]] for p in z.polygon]) for z in self._zones.zones]
        elapsed_s = max(time.perf_counter() - total_start, 1e-6)
        status = f"{self.camera_id} | people: {len(tracks)} | {1.0 / elapsed_s:.1f} fps"
        annotated = annotate_frame(
            frame_data, tracks, pose_result.poses, zones=zone_overlays, status_text=status
        )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        self._ema("detection", detection_ms)
        self._ema("pose", pose_ms)
        self._ema("activity", activity_ms)
        self._ema("total", total_ms)

        return FrameAnalysis(
            camera_id=self.camera_id,
            frame_id=frame_id,
            timestamp=timestamp,
            detections=detection_result,
            tracks=tracks,
            poses=pose_result.poses,
            activities=activities,
            fall_states=fall_states,
            crowd=crowd,
            events=events,
            annotated_frame=annotated,
            metrics={
                "detection_ms": detection_ms,
                "pose_ms": pose_ms,
                "activity_ms": activity_ms,
                "total_ms": total_ms,
                "people_count": len(tracks),
                "frames_processed": self._frame_count,
            },
        )

    # ------------------------------------------------------------------ #
    def _update_activity(
        self,
        track: TrackedPerson,
        pose: PersonPose | None,
        width: int,
        height: int,
        timestamp: float,
    ) -> tuple[str, ActivityPrediction]:
        track_id = track.track_id
        previous_pose = track.extra.get("last_pose")
        if pose is None:
            label = track.extra.get("activity", UNKNOWN_LABEL)
            return label, ActivityPrediction(label, 0.0, "carry-forward")
        features = self.feature_extractor.extract(pose, width, height, previous_pose)
        track.extra["last_pose"] = pose
        self.sequence_builder.push(track_id, features)
        if not self.sequence_builder.is_ready(track_id):
            label = track.extra.get("activity", UNKNOWN_LABEL)
            return label, ActivityPrediction(label, 0.0, "warming-up")
        window = self.sequence_builder.build(track_id)[0]
        self.sequence_builder.mark_classified(track_id)
        prediction = self.activity_classifier.classify(window)
        self.label_tracker.push(track_id, prediction.label)
        smoothed = self.label_tracker.smoothed(track_id) or prediction.label
        track.extra["activity_source"] = prediction.source
        return smoothed, prediction

    def _zone_events(self, track: TrackedPerson, zones_now: list[str]) -> list[Event]:
        events: list[Event] = []
        previous_zones = track.extra.get("zones", [])
        entered = set(zones_now) - set(previous_zones)
        exited = set(previous_zones) - set(zones_now)
        for zone_id in sorted(entered):
            event = self.event_engine.emit(
                EventType.PERSON_ENTERED_ZONE,
                track_id=track.track_id,
                metadata={"zone_id": zone_id},
            )
            if event:
                events.append(event)
        for zone_id in sorted(exited):
            event = self.event_engine.emit(
                EventType.PERSON_EXITED_ZONE,
                track_id=track.track_id,
                metadata={"zone_id": zone_id},
            )
            if event:
                events.append(event)
        track.extra["zones"] = zones_now
        return events

    def _persist_expired_tracks(self, width: int, height: int) -> None:
        if not self._persistence:
            return
        expired = [
            t for t in self.track_manager.finished_tracks if t.track_id not in self._persistence_recorded
        ]
        for track in expired[-20:]:
            label = track.extra.get("activity", UNKNOWN_LABEL)
            try:
                self._persistence.persist_track_summary(
                    camera_id=self.camera_id,
                    track=track,
                    activity_summary={"dominant_activity": label},
                    movement_summary={},
                    session_id=self.session_id,
                )
                self._persistence_recorded.add(track.track_id)
                self.sequence_builder.discard(track.track_id)
                self.label_tracker.discard(track.track_id)
                self.behavior_analyzer.forget_track(track.track_id)
                self.movement_analyzer.forget(track.track_id)
            except Exception:
                logger.exception("Failed to persist track summary")

    def _persist_activity_transition(
        self,
        track: TrackedPerson,
        previous: str,
        current: str,
        prediction: ActivityPrediction,
        timestamp: float,
    ) -> None:
        if not self._persistence:
            return
        try:
            self._persistence.persist_activity(
                camera_id=self.camera_id,
                track_id=track.track_id,
                activity=current,
                confidence=prediction.confidence,
                classifier=prediction.source,
                started_at=datetime.fromtimestamp(timestamp, tz=timezone.utc),
                session_id=self.session_id,
            )
        except Exception:
            logger.exception("Failed to persist activity record")

    def _maybe_persist_crowd(self, crowd: CrowdSnapshot, timestamp: float) -> None:
        if not self._persistence:
            return
        if timestamp - self._last_crowd_persist < CROWD_SNAPSHOT_INTERVAL_S:
            return
        self._last_crowd_persist = timestamp
        try:
            self._persistence.persist_crowd(
                camera_id=self.camera_id,
                captured_at=datetime.fromtimestamp(timestamp, tz=timezone.utc),
                snapshot=crowd,
                session_id=self.session_id,
            )
        except Exception:
            logger.exception("Failed to persist crowd snapshot")

    def _snapshot_hook(self, event: Event) -> str | None:
        """Capture the current annotated frame as an event snapshot."""
        frame = getattr(self, "_last_annotated", None)
        if frame is None:
            return None
        snapshots_dir = Path(self.settings.processing.snapshot_dir)
        name = f"{self.camera_id}_{event.event_type.value}_{int(time.time())}.jpg"
        path = snapshots_dir / name
        try:
            return save_snapshot(frame, str(path), self.settings.processing.annotated_jpeg_quality)
        except Exception:
            logger.exception("Snapshot save failed")
            return None

    def note_annotated(self, annotated: np.ndarray) -> None:
        self._last_annotated = annotated

    def _ema(self, key: str, value_ms: float, alpha: float = 0.15) -> None:
        prev = self._latency.get(key, 0.0)
        self._latency[key] = value_ms if prev == 0.0 else alpha * value_ms + (1 - alpha) * prev

    # ------------------------------------------------------------------ #
    @property
    def _persistence_recorded(self) -> set[int]:
        if not hasattr(self, "_recorded_track_ids"):
            self._recorded_track_ids: set[int] = set()
        return self._recorded_track_ids

    def latency_summary(self) -> dict[str, float]:
        return {k: round(v, 2) for k, v in self._latency.items()}

    def shutdown(self) -> None:
        """Persist any pending track summaries and close cleanly."""
        for track in self.track_manager.finished_tracks:
            if self._persistence and track.track_id not in self._persistence_recorded:
                try:
                    self._persistence.persist_track_summary(
                        camera_id=self.camera_id,
                        track=track,
                        activity_summary={"dominant_activity": track.extra.get("activity", UNKNOWN_LABEL)},
                        movement_summary={},
                        session_id=self.session_id,
                    )
                    self._persistence_recorded.add(track.track_id)
                except Exception:
                    logger.exception("Failed persisting track summary on shutdown")
