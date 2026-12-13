"""Monitoring zones: polygon regions with configurable crowd thresholds."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.config import CrowdConfig
from app.pose.geometry import point_in_polygon


@dataclass
class Zone:
    """A polygonal monitoring zone."""

    id: str
    name: str
    polygon: list[tuple[float, float]]
    thresholds: dict[str, int] = field(default_factory=dict)
    capacity: int | None = None

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon((x, y), self.polygon)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "polygon": [[round(x, 1), round(y, 1)] for x, y in self.polygon],
            "thresholds": self.thresholds,
            "capacity": self.capacity,
        }


class ZoneManager:
    """Holds zones for one camera and computes per-zone occupancy."""

    def __init__(self, zones: list[Zone] | None = None) -> None:
        self._zones: dict[str, Zone] = {z.id: z for z in (zones or [])}

    @property
    def zones(self) -> list[Zone]:
        return list(self._zones.values())

    def get(self, zone_id: str) -> Zone | None:
        return self._zones.get(zone_id)

    def add_zone(self, zone: Zone) -> None:
        self._zones[zone.id] = zone

    def remove_zone(self, zone_id: str) -> bool:
        return self._zones.pop(zone_id, None) is not None

    def zones_for_point(self, x: float, y: float) -> list[Zone]:
        """All zones containing the point (a person may be in several)."""
        return [z for z in self._zones.values() if z.contains(x, y)]

    def occupancy(self, person_centers: list[tuple[float, float]]) -> dict[str, list[int]]:
        """Map zone id -> track ids of people currently inside it."""
        occupancy: dict[str, list[int]] = {z.id: [] for z in self._zones.values()}
        for zone in self._zones.values():
            for idx, (x, y) in enumerate(person_centers):
                if zone.contains(x, y):
                    occupancy[zone.id].append(idx)
        return occupancy

    @classmethod
    def from_config(cls, config: CrowdConfig) -> ZoneManager:
        zones = [
            Zone(
                id=z.id,
                name=z.name or z.id,
                polygon=[(float(p[0]), float(p[1])) for p in z.polygon],
                thresholds=dict(z.thresholds),
                capacity=z.capacity,
            )
            for z in config.zones
        ]
        return cls(zones)


def classify_density(
    count: int,
    zone_thresholds: dict[str, int] | None,
    default_levels: dict[str, int],
) -> str:
    """Classify a person count into low/medium/high/very_high.

    Zone-specific thresholds override the defaults when provided.
    """
    levels = dict(default_levels)
    if zone_thresholds:
        for key, value in zone_thresholds.items():
            if key in levels:
                levels[key] = value
    if count <= levels["low"]:
        return "low"
    if count <= levels["medium"]:
        return "medium"
    if count <= levels["high"]:
        return "high"
    return "very_high"
