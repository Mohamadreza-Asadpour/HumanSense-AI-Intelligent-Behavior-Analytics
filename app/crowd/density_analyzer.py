"""Crowd density analysis.

IMPORTANT (accuracy note, repeated in README and API docs): density here is
a *bounding-box count approximation* — people entering/leaving frame edges
and occlusions make it an estimate, not a calibrated physical occupancy
measurement. Treat it as a screening signal for operations, not ground truth.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from app.core.config import CrowdConfig
from app.crowd.zone_manager import ZoneManager, classify_density
from app.tracking.track_manager import TrackedPerson

OVERALL_LEVELS = ("low", "medium", "high", "very_high")


@dataclass
class ZoneDensity:
    zone_id: str
    name: str
    person_count: int
    density_level: str
    capacity: int | None = None

    def to_dict(self) -> dict:
        return {
            "zone_id": self.zone_id,
            "name": self.name,
            "person_count": self.person_count,
            "density_level": self.density_level,
            "capacity": self.capacity,
        }


@dataclass
class CrowdSnapshot:
    timestamp: float
    camera_id: str
    total_count: int
    overall_level: str
    zones: list[ZoneDensity] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "camera_id": self.camera_id,
            "total_count": self.total_count,
            "overall_level": self.overall_level,
            "zones": [z.to_dict() for z in self.zones],
        }


class CrowdDensityAnalyzer:
    """Per-camera crowd analysis with zone breakdown and short history."""

    def __init__(self, config: CrowdConfig, camera_id: str, history_size: int = 600) -> None:
        self._config = config
        self._camera_id = camera_id
        self._zones = ZoneManager.from_config(config)
        self._history: deque[CrowdSnapshot] = deque(maxlen=history_size)
        self._threshold_events: dict[str, str] = {}  # scope -> last level emitted

    @property
    def zone_manager(self) -> ZoneManager:
        return self._zones

    def analyze(self, tracks: list[TrackedPerson], timestamp: float) -> CrowdSnapshot:
        centers = [t.center for t in tracks]
        occupancy = self._zones.occupancy(centers)

        zone_stats: list[ZoneDensity] = []
        for zone in self._zones.zones:
            count = len(occupancy.get(zone.id, []))
            level = classify_density(count, zone.thresholds, self._config.density_levels)
            zone_stats.append(
                ZoneDensity(
                    zone_id=zone.id,
                    name=zone.name,
                    person_count=count,
                    density_level=level,
                    capacity=zone.capacity,
                )
            )

        total = len(tracks)
        overall = classify_density(total, None, self._config.density_levels)
        snapshot = CrowdSnapshot(
            timestamp=timestamp,
            camera_id=self._camera_id,
            total_count=total,
            overall_level=overall,
            zones=zone_stats,
        )
        self._history.append(snapshot)
        return snapshot

    def threshold_exceeded(self, snapshot: CrowdSnapshot) -> str | None:
        """Return a scope id if a zone/overall level just exceeded 'medium'.

        Scopes: ``overall`` or ``zone:<id>``. Used by the pipeline to emit
        ``crowd_threshold_exceeded`` events with cooldown dedup.
        """
        for zone in snapshot.zones:
            if zone.person_count <= self._config.density_levels["medium"]:
                self._threshold_events.pop(f"zone:{zone.zone_id}", None)
                continue
            if self._threshold_events.get(f"zone:{zone.zone_id}") != "exceeded":
                self._threshold_events[f"zone:{zone.zone_id}"] = "exceeded"
                return f"zone:{zone.zone_id}"
        overall_over = snapshot.total_count > self._config.density_levels["medium"]
        if overall_over and self._threshold_events.get("overall") != "exceeded":
            self._threshold_events["overall"] = "exceeded"
            return "overall"
        self._threshold_events.pop("overall", None)
        return None

    def history(self, limit: int = 120) -> list[CrowdSnapshot]:
        """Most recent snapshots (oldest first) for charts."""
        items = list(self._history)
        return items[-limit:]

    def summary(self) -> dict:
        latest = self._history[-1] if self._history else None
        return {
            "camera_id": self._camera_id,
            "current_count": latest.total_count if latest else 0,
            "current_level": latest.overall_level if latest else "low",
            "zones": latest.to_dict()["zones"] if latest else [],
            "history_points": len(self._history),
        }
