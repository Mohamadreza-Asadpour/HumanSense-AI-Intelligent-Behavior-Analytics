"""Event engine: creation, validation, dedup/cooldown, snapshot hooks.

The engine is the single path through which analysis components create
events. It enforces:
* cooldown-based deduplication per (camera_id, event_type, track_id);
* severity classification;
* snapshot attachment (callback invoked for configured event types);
* delivery to the bus and to a pluggable persistence sink.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from app.core.config import EventsConfig
from app.events.event_bus import EventBus
from app.events.models import Event, EventType, Severity, utc_now_iso

logger = logging.getLogger("humansense.events")

#: Callback receiving (event, frame) and returning a snapshot path (or None).
SnapshotHook = Callable[[Event], str | None]
#: Callback persisting an event (e.g. into the database).
PersistenceSink = Callable[[Event], None]


class EventEngine:
    """Central event factory with cooldown dedup and snapshot support."""

    def __init__(
        self,
        camera_id: str,
        config: EventsConfig,
        bus: EventBus,
        snapshot_hook: SnapshotHook | None = None,
        persistence_sink: PersistenceSink | None = None,
        snapshot_event_types: list[str] | None = None,
    ) -> None:
        self._camera_id = camera_id
        self._config = config
        self._bus = bus
        self._snapshot_hook = snapshot_hook
        self._persistence_sink = persistence_sink
        self._snapshot_types = set(snapshot_event_types or [])
        self._lock = threading.Lock()
        self._last_emit: dict[tuple[str, int | None], float] = {}
        self._counters: dict[str, int] = {}

    # ------------------------------------------------------------------ #
    def emit(
        self,
        event_type: EventType,
        *,
        track_id: int | None = None,
        confidence: float = 1.0,
        severity: Severity | None = None,
        metadata: dict | None = None,
        message: str = "",
        timestamp: str | None = None,
        force: bool = False,
    ) -> Event | None:
        """Create and publish an event, respecting cooldowns.

        Returns None when suppressed by dedup. ``force=True`` bypasses
        cooldowns (used for system lifecycle events like stream reconnects
        after an explicit camera restart).
        """
        key = (event_type.value, track_id)
        now = time.time()
        if not force:
            cooldown = self._cooldown_for(event_type)
            with self._lock:
                last = self._last_emit.get(key, float("-inf"))
                if now - last < cooldown:
                    return None
                self._last_emit[key] = now
        else:
            with self._lock:
                self._last_emit[key] = now

        event = Event(
            event_type=event_type,
            camera_id=self._camera_id,
            track_id=track_id,
            timestamp=timestamp or utc_now_iso(),
            confidence=max(0.0, min(confidence, 1.0)),
            severity=severity or Severity.INFO,
            message=message,
            metadata=metadata or {},
        )

        # Snapshot support (synchronous, runs in the processing thread).
        if self._snapshot_hook is not None and event.event_type.value in self._snapshot_types:
            try:
                path = self._snapshot_hook(event)
                if path:
                    event.snapshot_path = path
                    event.metadata["snapshot_path"] = path
            except Exception:
                logger.exception("Snapshot capture failed for %s", event.event_type)

        self._bus.publish(event)
        with self._lock:
            self._counters[event_type.value] = self._counters.get(event_type.value, 0) + 1
        if self._persistence_sink is not None:
            try:
                self._persistence_sink(event)
            except Exception:
                logger.exception("Event persistence failed for %s", event.event_id)
        logger.info(
            "event type=%s camera=%s track=%s severity=%s confidence=%.2f",
            event.event_type.value,
            self._camera_id,
            track_id,
            event.severity.value,
            event.confidence,
        )
        return event

    # ------------------------------------------------------------------ #
    def _cooldown_for(self, event_type: EventType) -> float:
        return self._config.cooldowns.get(event_type.value, self._config.default_cooldown_seconds)

    def stats(self) -> dict:
        with self._lock:
            counters = dict(self._counters)
        return {
            "camera_id": self._camera_id,
            "events_emitted": sum(counters.values()),
            "by_type": counters,
        }
