"""Unit tests: event models, bus and engine."""

from __future__ import annotations

import threading

import pytest
from app.core.config import EventsConfig
from app.events.event_bus import AsyncQueueBridge, EventBus
from app.events.event_engine import EventEngine
from app.events.models import DEFAULT_SEVERITY, Event, EventType, Severity


class TestEventModel:
    def test_defaults_and_severity_mapping(self) -> None:
        event = Event(event_type=EventType.FALL_CONFIRMED, camera_id="cam_1", track_id=9)
        assert event.event_id
        assert event.severity is Severity.CRITICAL
        assert "track 9" in event.message

    def test_unknown_track_message(self) -> None:
        event = Event(event_type=EventType.CROWD_THRESHOLD_EXCEEDED, camera_id="cam_1")
        assert event.track_id is None

    def test_camera_required(self) -> None:
        import pydantic

        with pytest.raises(pydantic.ValidationError):
            Event(event_type=EventType.PERSON_DETECTED, camera_id="  ")

    def test_neutral_labels_only(self) -> None:
        allowed = {e.value for e in EventType}
        for label in ("unusual_movement", "sudden_motion", "prolonged_inactivity"):
            assert label in allowed
        # No accusatory vocabulary anywhere in the enum.
        forbidden = {"criminal", "threat", "suspicious_person"}
        assert not forbidden & allowed

    def test_all_types_have_default_severity(self) -> None:
        for event_type in EventType:
            assert event_type in DEFAULT_SEVERITY

    def test_websocket_dict_serializable(self) -> None:
        import json

        event = Event(event_type=EventType.PERSON_DETECTED, camera_id="c", track_id=1)
        payload = event.to_websocket_dict()
        assert payload["event_type"] == "person_detected"
        json.dumps(payload)


class TestEventBus:
    def test_pubsub_and_types_filter(self) -> None:
        bus = EventBus()
        received_all: list[Event] = []
        received_falls: list[Event] = []
        bus.subscribe(received_all.append)
        bus.subscribe(received_falls.append, event_types={"fall_confirmed"})
        bus.publish(Event(event_type=EventType.PERSON_DETECTED, camera_id="c"))
        bus.publish(Event(event_type=EventType.FALL_CONFIRMED, camera_id="c"))
        assert len(received_all) == 2
        assert [e.event_type for e in received_falls] == [EventType.FALL_CONFIRMED]

    def test_recent_buffer(self) -> None:
        bus = EventBus(max_buffer=5)
        for i in range(8):
            bus.publish(Event(event_type=EventType.PERSON_DETECTED, camera_id=f"c{i}"))
        recent = bus.recent(limit=3)
        assert len(recent) == 3
        assert recent[-1].camera_id == "c7"

    def test_failing_subscriber_does_not_break_others(self) -> None:
        bus = EventBus()
        good: list[Event] = []

        def bad(_event):
            raise RuntimeError("boom")

        bus.subscribe(bad)
        bus.subscribe(good.append)
        bus.publish(Event(event_type=EventType.PERSON_DETECTED, camera_id="c"))
        assert len(good) == 1

    def test_unsubscribe(self) -> None:
        bus = EventBus()
        received: list[Event] = []
        sub = bus.subscribe(received.append)
        bus.publish(Event(event_type=EventType.PERSON_DETECTED, camera_id="c"))
        bus.unsubscribe(sub)
        bus.publish(Event(event_type=EventType.PERSON_DETECTED, camera_id="c"))
        assert len(received) == 1

    def test_async_bridge_thread_to_loop(self) -> None:
        import asyncio

        async def scenario():
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue(maxsize=4)
            bridge = AsyncQueueBridge(loop, queue)
            bus = EventBus()
            bus.subscribe(bridge)

            def producer():
                for i in range(6):
                    bus.publish(Event(event_type=EventType.PERSON_DETECTED, camera_id=f"c{i}"))

            await asyncio.to_thread(producer)
            await asyncio.sleep(0.05)
            return queue

        queue = asyncio.run(scenario())
        # Queue capped at 4: newest kept, oldest dropped.
        assert queue.qsize() == 4


class TestEventEngine:
    def _engine(self, bus=None, cooldowns=None, snapshot_hook=None, snapshot_types=None):
        bus = bus or EventBus()
        config = EventsConfig(
            default_cooldown_seconds=5.0,
            cooldowns=cooldowns or {},
        )
        return EventEngine(
            "cam_1",
            config,
            bus,
            snapshot_hook=snapshot_hook,
            snapshot_event_types=snapshot_types or [],
        )

    def test_emit_creates_valid_event(self) -> None:
        bus = EventBus()
        engine = self._engine(bus)
        event = engine.emit(EventType.PERSON_DETECTED, track_id=3, confidence=0.8)
        assert event is not None
        assert event.camera_id == "cam_1"
        assert event.track_id == 3
        assert event.severity is DEFAULT_SEVERITY[EventType.PERSON_DETECTED]

    def test_cooldown_dedup_per_track(self) -> None:
        engine = self._engine()
        first = engine.emit(EventType.UNUSUAL_MOVEMENT, track_id=1)
        second = engine.emit(EventType.UNUSUAL_MOVEMENT, track_id=1)
        third = engine.emit(EventType.UNUSUAL_MOVEMENT, track_id=2)  # different track
        assert first is not None
        assert second is None  # same track within cooldown
        assert third is not None

    def test_force_bypasses_cooldown(self) -> None:
        engine = self._engine()
        assert engine.emit(EventType.STREAM_DISCONNECTED, force=True) is not None
        assert engine.emit(EventType.STREAM_DISCONNECTED, force=True) is not None

    def test_snapshot_hook_called_for_configured_types(self) -> None:
        calls: list[Event] = []

        def hook(event):
            calls.append(event)
            return "/snap/x.jpg"

        engine = self._engine(
            snapshot_hook=hook,
            snapshot_types=["fall_confirmed", "person_detected"],
        )
        event = engine.emit(EventType.FALL_CONFIRMED, track_id=1)
        assert event.snapshot_path == "/snap/x.jpg"
        engine.emit(EventType.UNUSUAL_MOVEMENT, track_id=1)
        assert len(calls) == 1  # unusual_movement not in snapshot types

    def test_failing_snapshot_hook_does_not_drop_event(self) -> None:
        def hook(_event):
            raise OSError("disk full")

        engine = self._engine(snapshot_hook=hook, snapshot_types=["fall_confirmed"])
        event = engine.emit(EventType.FALL_CONFIRMED, track_id=1, force=True)
        assert event is not None

    def test_persistence_sink_receives_events(self) -> None:
        persisted: list[Event] = []
        bus = EventBus()
        config = EventsConfig(default_cooldown_seconds=5.0)
        engine = EventEngine(
            "cam_1",
            config,
            bus,
            persistence_sink=persisted.append,
            snapshot_event_types=[],
        )
        engine.emit(EventType.PERSON_DETECTED, track_id=1)
        assert len(persisted) == 1

    def test_stats_counters(self) -> None:
        engine = self._engine()
        engine.emit(EventType.PERSON_DETECTED, track_id=1)
        engine.emit(EventType.PERSON_DETECTED, track_id=2)
        stats = engine.stats()
        assert stats["events_emitted"] == 2
        assert stats["by_type"]["person_detected"] == 2

    def test_thread_safety_under_concurrency(self) -> None:
        bus = EventBus()
        engine = self._engine(bus)
        results: list = []

        def emit_many():
            for i in range(50):
                event = engine.emit(EventType.PERSON_DETECTED, track_id=i % 5)
                if event:
                    results.append(event)

        threads = [threading.Thread(target=emit_many) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(results) >= 5
