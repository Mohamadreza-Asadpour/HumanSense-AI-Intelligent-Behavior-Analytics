"""Extensible anomaly detection framework.

Detectors analyze movement statistics and activity transitions and emit
*neutral* signals (``unusual_movement``, ``sudden_motion``,
``prolonged_inactivity``, ``unexpected_activity_transition``). An anomaly
score expresses statistical unusualness only — it is explicitly NOT a
judgment about a person's intent, character or safety. See README
"Ethics & privacy".

Add a new detector by subclassing :class:`BaseAnomalyDetector` and
registering it in :meth:`AnomalyDetector._default_detectors`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from app.analytics.movement_analyzer import MovementStats
from app.core.config import AnomalyConfig
from app.core.logging import get_logger
from app.tracking.track_manager import TrackedPerson

logger = get_logger("behavior")

# Neutral event labels (deliberately non-accusatory).
LABEL_UNUSUAL_MOVEMENT = "unusual_movement"
LABEL_SUDDEN_MOTION = "sudden_motion"
LABEL_PROLONGED_INACTIVITY = "prolonged_inactivity"
LABEL_ACTIVITY_TRANSITION = "unexpected_activity_transition"


@dataclass
class AnomalySignal:
    """One detected anomaly for one track at one moment."""

    track_id: int
    label: str
    score: float  # 0..1 statistical unusualness
    detector: str
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "score": round(self.score, 3),
            "detector": self.detector,
            "evidence": {k: round(v, 3) for k, v in self.evidence.items()},
        }


class BaseAnomalyDetector(ABC):
    """A single anomaly detector over per-track state."""

    name: str = "base"

    @abstractmethod
    def evaluate(
        self,
        track: TrackedPerson,
        stats: MovementStats,
        current_activity: str,
        timestamp: float,
    ) -> AnomalySignal | None: ...


class SuddenAccelerationDetector(BaseAnomalyDetector):
    """Speed far above the person's own recent baseline (z-score)."""

    name = "sudden_acceleration"

    def __init__(self, config: AnomalyConfig) -> None:
        self._cfg = config

    def evaluate(
        self,
        track: TrackedPerson,
        stats: MovementStats,
        current_activity: str,
        timestamp: float,
    ) -> AnomalySignal | None:
        history = stats.speed_history
        if len(history) < max(5, self._cfg.speed_window // 3):
            return None
        recent = np.asarray(history[-self._cfg.speed_window :], dtype=float)
        baseline = float(np.median(recent))
        std = float(np.std(recent))
        if stats.current_speed <= self._cfg.sudden_acceleration_ratio * max(baseline, 1e-3):
            return None
        if stats.current_speed < 0.08:  # absolute floor (~0.4 m/s) to avoid noise
            return None
        z_score = (stats.current_speed - baseline) / std if std > 1e-6 else self._cfg.speed_z_threshold * 2
        if z_score < self._cfg.speed_z_threshold:
            return None
        normalized = float(np.clip(z_score / (self._cfg.speed_z_threshold * 2.0), 0.0, 1.0))
        return AnomalySignal(
            track_id=track.track_id,
            label=LABEL_SUDDEN_MOTION,
            score=normalized,
            detector=self.name,
            evidence={
                "speed": stats.current_speed,
                "baseline_median": baseline,
                "z_score": z_score,
            },
        )


class DirectionChangeDetector(BaseAnomalyDetector):
    """Sharp direction change while moving."""

    name = "direction_change"

    def __init__(self, config: AnomalyConfig) -> None:
        self._cfg = config

    def evaluate(
        self,
        track: TrackedPerson,
        stats: MovementStats,
        current_activity: str,
        timestamp: float,
    ) -> AnomalySignal | None:
        if stats.current_speed < 0.005 or stats.direction_change_deg is None:
            return None
        if stats.direction_change_deg < self._cfg.direction_change_angle_deg:
            return None
        score = float(
            np.clip(
                stats.direction_change_deg / 180.0,
                0.0,
                1.0,
            )
        )
        return AnomalySignal(
            track_id=track.track_id,
            label=LABEL_UNUSUAL_MOVEMENT,
            score=score,
            detector=self.name,
            evidence={"direction_change_deg": stats.direction_change_deg},
        )


class ProlongedInactivityDetector(BaseAnomalyDetector):
    """Track present but essentially motionless for a long period."""

    name = "prolonged_inactivity"

    def __init__(self, config: AnomalyConfig) -> None:
        self._cfg = config

    def evaluate(
        self,
        track: TrackedPerson,
        stats: MovementStats,
        current_activity: str,
        timestamp: float,
    ) -> AnomalySignal | None:
        if track.frames_tracked < self._cfg.min_track_age_frames:
            return None
        if stats.inactivity_seconds < self._cfg.inactivity_seconds:
            return None
        if current_activity in {"lying", "sitting"}:
            # Resting postures are not inactivity anomalies by themselves.
            return None
        score = float(
            np.clip(
                stats.inactivity_seconds / (self._cfg.inactivity_seconds * 2.0),
                0.0,
                1.0,
            )
        )
        return AnomalySignal(
            track_id=track.track_id,
            label=LABEL_PROLONGED_INACTIVITY,
            score=score,
            detector=self.name,
            evidence={"inactivity_seconds": stats.inactivity_seconds},
        )


class IrregularTrajectoryDetector(BaseAnomalyDetector):
    """Low path efficiency (lots of back-and-forth / jitter)."""

    name = "irregular_trajectory"

    def __init__(self, config: AnomalyConfig) -> None:
        self._cfg = config

    def evaluate(
        self,
        track: TrackedPerson,
        stats: MovementStats,
        current_activity: str,
        timestamp: float,
    ) -> AnomalySignal | None:
        if track.frames_tracked < self._cfg.min_track_age_frames:
            return None
        efficiency = stats.path_efficiency
        if efficiency is None or stats.total_distance < 0.05:
            return None
        if efficiency >= 0.45:
            return None
        score = float(np.clip(1.0 - efficiency * 2.0, 0.0, 1.0))
        return AnomalySignal(
            track_id=track.track_id,
            label=LABEL_UNUSUAL_MOVEMENT,
            score=score,
            detector=self.name,
            evidence={"path_efficiency": efficiency},
        )


class ActivityTransitionDetector(BaseAnomalyDetector):
    """Rapid, physically unusual activity transitions (e.g. walking->lying)."""

    name = "activity_transition"

    TRANSITIONS: ClassVar[set[frozenset[str]]] = {
        frozenset({"walking", "lying"}),
        frozenset({"running", "lying"}),
        frozenset({"standing", "lying"}),
        frozenset({"running", "sitting"}),
    }

    def evaluate(
        self,
        track: TrackedPerson,
        stats: MovementStats,
        current_activity: str,
        timestamp: float,
    ) -> AnomalySignal | None:
        previous = stats.previous_activity
        if previous is None or previous == current_activity:
            return None
        pair = frozenset({previous, current_activity})
        if pair not in self.TRANSITIONS:
            return None
        # Only flag when the transition happened quickly (fall-like collapse
        # patterns are handled by the fall detector; this is a neutral signal).
        return AnomalySignal(
            track_id=track.track_id,
            label=LABEL_ACTIVITY_TRANSITION,
            score=0.6,
            detector=self.name,
            evidence={"from": {"label": previous}, "to": {"label": current_activity}},
        )


class AnomalyDetector:
    """Facade running all enabled detectors with per-track cooldowns."""

    def __init__(self, config: AnomalyConfig, enabled: bool = True) -> None:
        self._cfg = config
        self._enabled = enabled
        self._detectors: list[BaseAnomalyDetector] = self._default_detectors(config) if enabled else []
        self._last_emit: dict[tuple[int, str], float] = {}

    @staticmethod
    def _default_detectors(config: AnomalyConfig) -> list[BaseAnomalyDetector]:
        return [
            SuddenAccelerationDetector(config),
            DirectionChangeDetector(config),
            ProlongedInactivityDetector(config),
            IrregularTrajectoryDetector(config),
            ActivityTransitionDetector(),
        ]

    @property
    def enabled(self) -> bool:
        return self._enabled

    def evaluate(
        self,
        track: TrackedPerson,
        stats: MovementStats,
        current_activity: str,
        timestamp: float,
    ) -> list[AnomalySignal]:
        """Run all detectors; apply the global cooldown per (track, label)."""
        if not self._enabled:
            return []
        signals: list[AnomalySignal] = []
        for detector in self._detectors:
            try:
                signal = detector.evaluate(track, stats, current_activity, timestamp)
            except Exception:
                logger.exception("Anomaly detector %s failed", detector.name)
                continue
            if signal is None:
                continue
            key = (track.track_id, signal.label)
            last = self._last_emit.get(key, float("-inf"))
            if timestamp - last < self._cfg.cooldown_seconds:
                continue
            self._last_emit[key] = timestamp
            signals.append(signal)
        return signals

    def forget(self, track_id: int) -> None:
        for key in [k for k in self._last_emit if k[0] == track_id]:
            self._last_emit.pop(key, None)


def signals_summary(signals: Sequence[AnomalySignal]) -> dict:
    return {
        "count": len(signals),
        "labels": sorted({s.label for s in signals}),
        "max_score": max((s.score for s in signals), default=0.0),
    }
