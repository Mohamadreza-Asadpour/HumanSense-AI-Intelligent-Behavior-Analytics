"""Track lifecycle management: persistent per-person state with history.

:clas:`TrackManager` turns per-frame associations into persistent
:class:`TrackedPerson` records with trajectory history, first/last-seen
timestamps and expiry handling. Downstream analyzers (pose, activity, fall,
anomaly) attach their per-track state to ``TrackedPerson.extra`` so this
module stays free of analysis logic.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.core.config import TrackingConfig
from app.core.logging import get_logger
from app.detection.detector import Detection
from app.pose.geometry import BBox, bbox_center
from app.tracking.tracker import BaseTracker, TrackAssociation, create_tracker

logger = get_logger("tracking")


@dataclass(slots=True)
class TrajectoryPoint:
    """One position sample of a person's path."""

    frame_id: int
    timestamp: float
    center_x: float
    center_y: float
    bbox: BBox
    confidence: float


@dataclass
class TrackedPerson:
    """A persistently tracked person (session-scoped identity)."""

    track_id: int
    bbox: BBox
    confidence: float
    first_seen: float
    last_seen: float
    first_frame: int
    last_frame: int
    frames_tracked: int = 0
    frames_missing: int = 0
    trajectory: deque[TrajectoryPoint] = field(default_factory=lambda: deque(maxlen=300))
    #: Free-form per-track state used by pose/activity/fall/anomaly analyzers.
    extra: dict = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        return bbox_center(self.bbox)

    @property
    def age_seconds(self) -> float:
        return max(self.last_seen - self.first_seen, 0.0)

    def to_dict(self) -> dict:
        recent = list(self.trajectory)[-30:]
        return {
            "track_id": self.track_id,
            "bbox": [round(v, 1) for v in self.bbox],
            "confidence": round(self.confidence, 3),
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "age_seconds": round(self.age_seconds, 2),
            "frames_tracked": self.frames_tracked,
            "trajectory": [
                {
                    "frame_id": p.frame_id,
                    "timestamp": round(p.timestamp, 3),
                    "center": [round(p.center_x, 1), round(p.center_y, 1)],
                }
                for p in recent
            ],
            "extra_keys": sorted(self.extra.keys()),
        }


class TrackManager:
    """Maintains active tracks for one camera stream."""

    def __init__(self, config: TrackingConfig, tracker: BaseTracker | None = None) -> None:
        self._config = config
        self._tracker = tracker or create_tracker(config)
        self._tracks: dict[int, TrackedPerson] = {}
        self._finished: deque[TrackedPerson] = deque(maxlen=200)
        self._on_track_finished = None  # optional callback(track_id, summary)

    @property
    def active_tracks(self) -> list[TrackedPerson]:
        return list(self._tracks.values())

    def get(self, track_id: int) -> TrackedPerson | None:
        return self._tracks.get(track_id)

    @property
    def finished_tracks(self) -> list[TrackedPerson]:
        return list(self._finished)

    def update(
        self,
        detections: Sequence[Detection],
        frame_id: int,
        timestamp: float,
    ) -> list[TrackedPerson]:
        """Associate detections, update track state, expire stale tracks.

        Returns the list of tracks seen in this frame.
        """
        associations: list[TrackAssociation] = self._tracker.associate(list(detections), frame_id, timestamp)
        matched_ids = set()
        for association in associations:
            track = self._tracks.get(association.track_id)
            det = association.detection
            if track is None:
                track = TrackedPerson(
                    track_id=association.track_id,
                    bbox=det.bbox,
                    confidence=det.confidence,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    first_frame=frame_id,
                    last_frame=frame_id,
                    frames_tracked=1,
                    trajectory=deque(maxlen=self._config.max_history),
                )
                self._tracks[association.track_id] = track
            else:
                track.bbox = det.bbox
                track.confidence = det.confidence
                track.last_seen = timestamp
                track.last_frame = frame_id
                track.frames_tracked += 1
                track.frames_missing = 0
            matched_ids.add(association.track_id)
            track.trajectory.append(
                TrajectoryPoint(
                    frame_id=frame_id,
                    timestamp=timestamp,
                    center_x=track.center[0],
                    center_y=track.center[1],
                    bbox=det.bbox,
                    confidence=det.confidence,
                )
            )

        # Tracks not matched this frame.
        expired: list[int] = []
        for track_id, track in self._tracks.items():
            if track_id in matched_ids:
                continue
            track.frames_missing += 1
            if track.frames_missing > self._config.track_buffer:
                expired.append(track_id)
        for track_id in expired:
            finished = self._tracks.pop(track_id)
            self._finished.append(finished)
            logger.debug("Track %d expired after %d frames", track_id, finished.frames_tracked)
        return [self._tracks[tid] for tid in matched_ids if tid in self._tracks]

    def stats(self) -> dict:
        return {
            "active_tracks": len(self._tracks),
            "finished_tracks": len(self._finished),
            "total_people_seen": len(self._tracks) + len(self._finished),
        }

    def reset(self) -> None:
        self._tracker.reset()
        self._tracks.clear()
        self._finished.clear()
