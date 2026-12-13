"""Multi-person tracking.

Primary tracker: BYTETrack (via Ultralytics' maintained implementation)
wrapping per-stream tracker state. Fallback: a deterministic IoU + Hungarian
assignment tracker with pure NumPy/SciPy, used when ultralytics is not
installed or explicitly selected via ``tracking.tracker: iou``.

Track ids are session-scoped integers; they encode no identity — see the
privacy notes in the README.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.core.config import TrackingConfig
from app.detection.detector import Detection
from app.pose.geometry import bbox_iou


@dataclass(frozen=True, slots=True)
class TrackAssociation:
    """A detection matched to a (possibly brand new) track id."""

    track_id: int
    detection: Detection


class BaseTracker(ABC):
    """Frame-to-frame bbox association interface."""

    @abstractmethod
    def associate(
        self, detections: Sequence[Detection], frame_id: int, timestamp: float
    ) -> list[TrackAssociation]: ...

    @abstractmethod
    def reset(self) -> None: ...


class _DetectionView:
    """Minimal Results-like view for Ultralytics' BYTETracker.update().

    Exposes exactly what the tracker touches: ``.xywh`` (center format),
    ``.conf``, ``.cls`` and boolean mask indexing.
    """

    __slots__ = ("cls", "conf", "xywh")

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray | slice) -> _DetectionView:
        return _DetectionView(self.xywh[mask], self.conf[mask], self.cls[mask])


class UltralyticsByteTrackTracker(BaseTracker):
    """BYTETrack from Ultralytics, one instance per stream."""

    def __init__(self, config: TrackingConfig) -> None:
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import IterableSimpleNamespace
        except ImportError as exc:  # pragma: no cover - install-dependent
            raise ImportError(
                "tracking.tracker='bytetrack' requires ultralytics. Install it or set tracking.tracker='iou'."
            ) from exc
        args = IterableSimpleNamespace(
            track_high_thresh=max(config.match_threshold - 0.3, 0.10),
            track_low_thresh=0.10,
            new_track_thresh=config.match_threshold - 0.30 if config.match_threshold > 0.3 else 0.30,
            track_buffer=config.track_buffer,
            match_thresh=config.match_threshold,
            fuse_score=True,
        )
        self._tracker = BYTETracker(args)

    def associate(
        self, detections: Sequence[Detection], frame_id: int, timestamp: float
    ) -> list[TrackAssociation]:
        if not detections:
            # Advance tracker state even on empty frames so lost tracks expire.
            self._tracker.update(
                _DetectionView(
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                )
            )
            return []
        xywh = np.array(
            [
                [
                    (d.bbox[0] + d.bbox[2]) / 2,
                    (d.bbox[1] + d.bbox[3]) / 2,
                    d.bbox[2] - d.bbox[0],
                    d.bbox[3] - d.bbox[1],
                ]
                for d in detections
            ],
            dtype=np.float32,
        )
        conf = np.array([d.confidence for d in detections], dtype=np.float32)
        cls = np.zeros(len(detections), dtype=np.float32)
        output = self._tracker.update(_DetectionView(xywh, conf, cls))
        associations: list[TrackAssociation] = []
        if output.size == 0:
            return associations
        # Rows: [x1, y1, x2, y2, track_id, score, cls, detection_idx]
        for row in output:
            det_index = int(row[7])
            if 0 <= det_index < len(detections):
                associations.append(TrackAssociation(track_id=int(row[4]), detection=detections[det_index]))
        return associations

    def reset(self) -> None:
        self._tracker.reset()


class IoUGreedyTracker(BaseTracker):
    """Deterministic IoU association with Hungarian assignment.

    Kept dependency-light (numpy + scipy only) and fully deterministic, which
    makes it the tracker used in the default test suite.
    """

    def __init__(self, config: TrackingConfig, min_new_confidence: float = 0.3) -> None:
        self._config = config
        self._min_new_confidence = min_new_confidence
        self._min_match_iou = 0.10
        self._next_id = 1
        # track_id -> (bbox, frames_missing, last_confidence)
        self._active: dict[int, tuple[tuple[float, float, float, float], int, float]] = {}

    def associate(
        self, detections: Sequence[Detection], frame_id: int, timestamp: float
    ) -> list[TrackAssociation]:
        results: list[TrackAssociation] = []
        if not self._active:
            for det in detections:
                if det.confidence >= self._min_new_confidence:
                    results.append(TrackAssociation(self._spawn(det), det))
            return results

        track_ids = list(self._active.keys())
        iou_matrix = np.zeros((len(track_ids), len(detections)), dtype=np.float64)
        for t_row, tid in enumerate(track_ids):
            tbox = self._active[tid][0]
            for d_col, det in enumerate(detections):
                iou_matrix[t_row, d_col] = bbox_iou(tbox, det.bbox)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        if iou_matrix.size > 0:
            rows, cols = linear_sum_assignment(1.0 - iou_matrix)
            for row, col in zip(rows, cols):
                tid = track_ids[row]
                det = detections[col]
                if iou_matrix[row, col] >= self._min_match_iou:
                    matched_tracks.add(tid)
                    matched_dets.add(col)
                    results.append(TrackAssociation(tid, det))
                    # Refresh stored state so the next frame associates
                    # against the person's current position.
                    self._active[tid] = (det.bbox, 0, det.confidence)

        # Unmatched detections -> new tracks.
        for d_col, det in enumerate(detections):
            if d_col in matched_dets or det.confidence < self._min_new_confidence:
                continue
            results.append(TrackAssociation(self._spawn(det), det))

        # Age unmatched tracks; expire after track_buffer misses.
        for tid in track_ids:
            if tid in matched_tracks:
                continue
            bbox, missing, conf = self._active[tid]
            missing += 1
            if missing > self._config.track_buffer:
                del self._active[tid]
            else:
                self._active[tid] = (bbox, missing, conf)
        return results

    def _spawn(self, det: Detection) -> int:
        tid = self._next_id
        self._next_id += 1
        self._active[tid] = (det.bbox, 0, det.confidence)
        return tid

    def reset(self) -> None:
        self._active.clear()
        self._next_id = 1


def create_tracker(config: TrackingConfig) -> BaseTracker:
    """Factory honoring ``tracking.tracker`` config with graceful fallback."""
    if config.tracker == "bytetrack":
        try:
            return UltralyticsByteTrackTracker(config)
        except ImportError:
            from app.core.logging import get_logger

            get_logger("tracking").warning("ultralytics unavailable; falling back to IoU tracker")
    return IoUGreedyTracker(config)
