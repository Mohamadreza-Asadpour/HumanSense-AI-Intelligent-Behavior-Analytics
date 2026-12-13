"""Thread-safe event bus connecting the processing threads to async consumers."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from app.events.models import Event, EventType

logger = logging.getLogger("humansense.events")


@dataclass(frozen=True)
class Subscription:
    """Handle returned by :meth:`EventBus.subscribe`."""

    token: int
    callback: Callable[[Event], None]
    event_types: frozenset[str] | None


class EventBus:
    """Synchronous, thread-safe publish/subscribe hub.

    Producers are the (threaded) processing pipelines; consumers may be
    plain callables (DB writer) or asyncio bridges (:class:`AsyncQueueBridge`)
    feeding WebSocket endpoints.
    """

    def __init__(self, max_buffer: int = 1000) -> None:
        self._subscribers: dict[int, Subscription] = {}
        self._lock = threading.Lock()
        self._next_token = 1
        self._recent: deque[Event] = deque(maxlen=max_buffer)

    def subscribe(
        self,
        callback: Callable[[Event], None],
        event_types: set[str] | None = None,
    ) -> Subscription:
        subscription = Subscription(
            token=self._next_token,
            callback=callback,
            event_types=frozenset(event_types) if event_types else None,
        )
        self._next_token += 1
        with self._lock:
            self._subscribers[subscription.token] = subscription
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        with self._lock:
            self._subscribers.pop(subscription.token, None)

    def publish(self, event: Event) -> None:
        """Deliver an event to all matching subscribers.

        A failing callback is logged and skipped — one bad consumer can
        never block or break event delivery for the others.
        """
        with self._lock:
            self._recent.append(event)
            subscribers = list(self._subscribers.values())
        for subscription in subscribers:
            if (
                subscription.event_types is not None
                and event.event_type.value not in subscription.event_types
            ):
                continue
            try:
                subscription.callback(event)
            except Exception:
                logger.exception(
                    "Event subscriber %s failed for %s",
                    subscription.token,
                    event.event_type,
                )

    def recent(self, limit: int = 100) -> list[Event]:
        """Most recent events (oldest first) from the in-memory buffer."""
        with self._lock:
            items = list(self._recent)
        return items[-limit:]

    def publish_system_event(self, event_type: EventType, camera_id: str, message: str) -> Event:
        """Convenience for system lifecycle events (stream up/down)."""
        from app.events.models import Event as EventModel

        event = EventModel(event_type=event_type, camera_id=camera_id, message=message)
        self.publish(event)
        return event


class AsyncQueueBridge:
    """Forward bus events into an asyncio queue (crossing thread->loop)."""

    def __init__(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue, maxsize: int = 200) -> None:
        self._loop = loop
        self._queue = queue
        self._maxsize = maxsize

    def __call__(self, event: Event) -> None:
        def _put() -> None:
            if self._queue.full():
                try:
                    self._queue.get_nowait()  # drop oldest, keep freshest
                except asyncio.QueueEmpty:
                    pass
            self._queue.put_nowait(event)

        self._loop.call_soon_threadsafe(_put)
