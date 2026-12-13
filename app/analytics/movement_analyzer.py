"""Movement and trajectory analytics.

Per-track kinematics derived from tracked trajectory history: speed,
distance, direction, path efficiency, inactivity and zone transitions.

UNITS: distances are expressed in *frame-normalized units* (fractions of the
frame diagonal) and speeds in normalized units per frame. Pixel values are
also reported for convenience. Real-world units (m/s) are NOT produced —
without camera calibration such numbers would be fiction (see README,
"Limitations").
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from app.core.config import AnomalyConfig  # noqa: F401  (typing reference)
from app.core.logging import get_logger
from app.pose.geometry import euclidean_distance
from app.tracking.track_manager import TrackedPerson

logger = get_logger("analytics")

INACTIVITY_SPEED_FLOOR = 0.02  # normalized units/second: below = stationary


@dataclass
class MovementStats:
    """Kinematic summary for one track at one moment.

    Speeds are normalized units per SECOND (fps-independent); pixel speeds
    are also provided for convenience.
    """

    track_id: int
    current_speed: float = 0.0  # normalized units / second
    current_speed_px_per_s: float = 0.0  # pixels / second
    average_speed: float = 0.0
    total_distance: float = 0.0  # normalized units (path length)
    net_displacement: float = 0.0  # first->last point distance
    direction_deg: float | None = None  # heading of last displacement
    direction_change_deg: float | None = None
    path_efficiency: float | None = None  # net displacement / path length
    inactivity_seconds: float = 0.0
    zone_transitions: int = 0
    current_zones: list[str] = field(default_factory=list)
    speed_history: list[float] = field(default_factory=list)
    previous_activity: str | None = None

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "current_speed": round(self.current_speed, 5),
            "current_speed_px_per_s": round(self.current_speed_px_per_s, 1),
            "average_speed": round(self.average_speed, 5),
            "total_distance": round(self.total_distance, 3),
            "net_displacement": round(self.net_displacement, 3),
            "direction_deg": round(self.direction_deg, 1) if self.direction_deg is not None else None,
            "direction_change_deg": (
                round(self.direction_change_deg, 1) if self.direction_change_deg is not None else None
            ),
            "path_efficiency": (round(self.path_efficiency, 3) if self.path_efficiency is not None else None),
            "inactivity_seconds": round(self.inactivity_seconds, 1),
            "zone_transitions": self.zone_transitions,
            "current_zones": self.current_zones,
            "previous_activity": self.previous_activity,
        }


class MovementAnalyzer:
    """Computes MovementStats per track from its trajectory each frame."""

    def __init__(self, inactivity_speed_floor: float = INACTIVITY_SPEED_FLOOR) -> None:
        self._floor = inactivity_speed_floor
        self._state: dict[int, dict] = {}

    def update(
        self,
        track: TrackedPerson,
        frame_width: int,
        frame_height: int,
        zones: Sequence[str] | None = None,
        timestamp: float | None = None,
    ) -> MovementStats:
        diag = math.hypot(frame_width, frame_height)
        points = list(track.trajectory)
        state = self._state.setdefault(
            track.track_id,
            {"speed_history": [], "last_zones": set(), "zone_transitions": 0, "initialized": False},
        )
        stats = MovementStats(track_id=track.track_id)
        stats.previous_activity = state.get("previous_activity")

        if len(points) >= 2:
            recent = points[-60:]
            distances = [
                math.hypot(b.center_x - a.center_x, b.center_y - a.center_y)
                for a, b in zip(points[:-1], points[1:])
            ]
            total_px = float(sum(distances))
            net_px = euclidean_distance(
                (points[0].center_x, points[0].center_y),
                (points[-1].center_x, points[-1].center_y),
            )
            stats.total_distance = total_px / diag
            stats.net_displacement = net_px / diag
            stats.path_efficiency = (
                stats.net_displacement / stats.total_distance if stats.total_distance > 1e-6 else None
            )

            # Current speed: last displacement per second (timestamps).
            last_dx = points[-1].center_x - points[-2].center_x
            last_dy = points[-1].center_y - points[-2].center_y
            step = math.hypot(last_dx, last_dy)
            dt = max(points[-1].timestamp - points[-2].timestamp, 1e-3)
            stats.current_speed = (step / diag) / dt
            stats.current_speed_px_per_s = step / dt
            if step > 1e-6:
                heading = math.degrees(math.atan2(last_dy, last_dx))
                stats.direction_deg = heading
                prev = state.get("last_heading")
                if prev is not None:
                    delta = abs(heading - prev)
                    stats.direction_change_deg = min(delta, 360.0 - delta)
                state["last_heading"] = heading

            # Speed history in normalized units per second.
            speed_values = []
            for a, b in zip(recent[:-1], recent[1:]):
                d = math.hypot(b.center_x - a.center_x, b.center_y - a.center_y)
                dts = max(b.timestamp - a.timestamp, 1e-3)
                speed_values.append((d / diag) / dts)
            state["speed_history"] = (state["speed_history"] + speed_values[-90:])[-90:]
            stats.speed_history = list(state["speed_history"])
            stats.average_speed = float(np.mean(stats.speed_history)) if stats.speed_history else 0.0

        # Inactivity tracking.
        if stats.current_speed <= self._floor:
            prev_ts = state.get("active_ts", track.first_seen)
            ref = timestamp if timestamp is not None else track.last_seen
            stats.inactivity_seconds = max(ref - prev_ts, 0.0)
        else:
            ref = timestamp if timestamp is not None else track.last_seen
            state["active_ts"] = ref
            stats.inactivity_seconds = 0.0

        # Zone transitions.
        current_zones = sorted(zones or [])
        stats.current_zones = current_zones
        last_zones: set[str] = state["last_zones"]
        current_set = set(current_zones)
        if state.get("initialized", False) and last_zones != current_set:
            state["zone_transitions"] += len(last_zones.symmetric_difference(current_set))
        stats.zone_transitions = state["zone_transitions"]
        state["last_zones"] = current_set
        state["initialized"] = True

        return stats

    def note_activity(self, track_id: int, previous_activity: str | None) -> None:
        state = self._state.setdefault(track_id, {})
        state["previous_activity"] = previous_activity

    def stats_for(self, track: TrackedPerson) -> MovementStats | None:
        """Rebuild lightweight stats (used when full recompute is unneeded)."""
        state = self._state.get(track.track_id)
        if state is None:
            return None
        stats = MovementStats(track_id=track.track_id)
        stats.speed_history = list(state.get("speed_history", []))
        stats.zone_transitions = state.get("zone_transitions", 0)
        stats.current_zones = sorted(state.get("last_zones", set()))
        stats.previous_activity = state.get("previous_activity")
        return stats

    def forget(self, track_id: int) -> None:
        self._state.pop(track_id, None)


class CameraMovementAggregator:
    """Aggregated movement statistics for one camera over its lifetime."""

    def __init__(self) -> None:
        self._total_distance_norm = 0.0
        self._speed_samples: list[float] = []
        self._people_seen = 0
        self._known_ids: set[int] = set()

    def observe(self, stats: MovementStats, track: TrackedPerson) -> None:
        if track.track_id not in self._known_ids:
            self._known_ids.add(track.track_id)
            self._people_seen += 1
        if stats.current_speed > 0:
            self._speed_samples.append(stats.current_speed)
            if len(self._speed_samples) > 5000:
                del self._speed_samples[: len(self._speed_samples) - 5000]

    def summary(self) -> dict:
        speeds = self._speed_samples
        return {
            "people_seen": self._people_seen,
            "avg_speed": round(float(np.mean(speeds)), 5) if speeds else 0.0,
            "max_speed": round(float(np.max(speeds)), 5) if speeds else 0.0,
            "speed_samples": len(speeds),
        }
