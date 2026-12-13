"""Per-camera processing worker.

Owns an :class:`AsyncVideoSource` and a :class:`FramePipeline`; reads frames
on a dedicated thread, runs analysis at the configured target fps, publishes
annotated frames to live-view subscribers and reports rich status.

Design guarantees:
* The API never calls into inference directly — it reads the latest
  :class:`FrameAnalysis` snapshot or subscribes to frame queues.
* Overload handling: in live mode only the freshest frame is analyzed
  (stale frames are dropped and counted); analysis pacing respects
  ``processing.target_fps``.
* Graceful shutdown: ``stop()`` ends the reader, joins the worker, releases
  the capture device and persists pipeline state.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from app.core.config import AppConfig
from app.events.event_bus import EventBus
from app.events.models import EventType
from app.processing.pipeline import FrameAnalysis, FramePipeline
from app.processing.video_source import (
    AsyncVideoSource,
    Frame,
    StreamHealth,
    VideoSource,
    create_source,
)

logger = logging.getLogger("humansense.processor")


@dataclass
class ProcessorStats:
    camera_id: str
    running: bool = False
    state: str = "idle"
    fps: float = 0.0
    frames_processed: int = 0
    frames_captured: int = 0
    frames_dropped: int = 0
    people_count: int = 0
    latency: dict[str, float] = field(default_factory=dict)
    health: dict | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "running": self.running,
            "state": self.state,
            "fps": round(self.fps, 2),
            "frames_processed": self.frames_processed,
            "frames_captured": self.frames_captured,
            "frames_dropped": self.frames_dropped,
            "people_count": self.people_count,
            "latency_ms": self.latency,
            "stream_health": self.health,
            "error": self.error,
        }


class VideoProcessor:
    """Threaded analysis worker for one camera."""

    def __init__(
        self,
        camera_id: str,
        source: str,
        settings: AppConfig,
        bus: EventBus,
        pipeline: FramePipeline,
        source_kwargs: dict | None = None,
    ) -> None:
        self.camera_id = camera_id
        self._settings = settings
        self._bus = bus
        self._pipeline = pipeline
        proc = settings.processing
        underlying: VideoSource = create_source(
            source,
            connect_timeout_s=5.0,
            **(source_kwargs or {}),
        )
        self._source = AsyncVideoSource(
            underlying,
            buffer_size=proc.frame_queue_size,
            reconnect_delay_s=3.0,
            max_reconnect_attempts=5,
            on_state_change=self._on_stream_state_change,
        )
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._latest_analysis: FrameAnalysis | None = None
        self._analysis_lock = threading.Lock()
        self._frame_subscribers: dict[int, queue.Queue] = {}
        self._sub_lock = threading.Lock()
        self._next_sub_id = 1
        self._last_analysis_ts = 0.0
        self._measured_fps = 0.0
        self._error: str | None = None
        self._running = False

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self._running:
            raise RuntimeError(f"Processor {self.camera_id} already running")
        self._stop_event.clear()
        self._source.open()
        self._worker = threading.Thread(target=self._run, name=f"processor-{self.camera_id}", daemon=True)
        self._worker.start()
        self._running = True
        logger.info("Processor started for %s", self.camera_id)

    def stop(self, timeout: float = 5.0) -> None:
        if not self._running:
            return
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=timeout)
        self._worker = None
        self._source.stop()
        self._pipeline.shutdown()
        self._running = False
        with self._sub_lock:
            self._frame_subscribers.clear()
        logger.info("Processor stopped for %s", self.camera_id)

    @property
    def running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------ #
    # Live frame fan-out
    # ------------------------------------------------------------------ #
    def subscribe_frames(self, maxsize: int = 4) -> tuple[int, queue.Queue[FrameAnalysis]]:
        q: queue.Queue = queue.Queue(maxsize=maxsize)
        with self._sub_lock:
            sub_id = self._next_sub_id
            self._next_sub_id += 1
            self._frame_subscribers[sub_id] = q
        return sub_id, q

    def unsubscribe_frames(self, sub_id: int) -> None:
        with self._sub_lock:
            self._frame_subscribers.pop(sub_id, None)

    def latest_analysis(self) -> FrameAnalysis | None:
        with self._analysis_lock:
            return self._latest_analysis

    def status(self) -> ProcessorStats:
        health: StreamHealth = self._source.health
        analysis = self.latest_analysis()
        stats = ProcessorStats(
            camera_id=self.camera_id,
            running=self._running,
            state=health.state if not self._running else health.state,
            fps=self._measured_fps,
            frames_processed=self._pipeline._frame_count,
            frames_captured=health.frames_captured,
            frames_dropped=health.frames_dropped,
            people_count=len(analysis.tracks) if analysis else 0,
            latency=self._pipeline.latency_summary(),
            health=health.to_dict(),
            error=self._error,
        )
        return stats

    # ------------------------------------------------------------------ #
    # Worker loop
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        # Live sources are paced to target_fps and always analyze the
        # freshest frame; file sources process EVERY frame (offline mode,
        # no drops — wall-clock may exceed the video duration on slow CPUs).
        pace_live = self._source.is_live
        min_interval = 1.0 / self._settings.processing.target_fps
        last_process = 0.0
        while not self._stop_event.is_set():
            frame = self._source.read(timeout=0.5)
            if frame is None:
                if not pace_live:
                    health = self._source.health
                    if health.state in ("ended", "closed"):
                        break  # file finished: worker exits cleanly
                continue
            now = time.time()
            if pace_live and now - last_process < min_interval:
                continue
            last_process = now
            try:
                analysis = self._analyze(frame)
            except Exception as exc:
                self._error = str(exc)
                logger.exception("Pipeline error on %s", self.camera_id)
                continue
            self._publish(analysis)

    def _analyze(self, frame: Frame) -> FrameAnalysis:
        data = frame.data
        max_width = self._settings.processing.max_frame_width
        if max_width and data.shape[1] > max_width:
            scale = max_width / data.shape[1]
            data = cv2_resize(data, int(data.shape[1] * scale), int(data.shape[0] * scale))
        analysis = self._pipeline.process_frame(data, frame.frame_id, frame.timestamp)
        if analysis.annotated_frame is not None:
            self._pipeline.note_annotated(analysis.annotated_frame)
        with self._analysis_lock:
            self._latest_analysis = analysis
        now = time.time()
        if self._last_analysis_ts > 0:
            interval = max(now - self._last_analysis_ts, 1e-6)
            instant = 1.0 / interval
            self._measured_fps = 0.2 * instant + 0.8 * self._measured_fps
        self._last_analysis_ts = now
        return analysis

    def _publish(self, analysis: FrameAnalysis) -> None:
        with self._sub_lock:
            subscribers = list(self._frame_subscribers.values())
        for q in subscribers:
            try:
                q.put_nowait(analysis)
            except queue.Full:
                # Drop the oldest frame for this slow subscriber.
                try:
                    q.get_nowait()
                    q.put_nowait(analysis)
                except (queue.Empty, queue.Full):
                    pass

    def _on_stream_state_change(self, state: str) -> None:
        if state == "error":
            self._error = "stream error"
            self._bus.publish_system_event(EventType.STREAM_DISCONNECTED, self.camera_id, "Video stream lost")
        elif state == "connected":
            self._error = None
            self._bus.publish_system_event(
                EventType.STREAM_RECONNECTED, self.camera_id, "Video stream connected"
            )


def cv2_resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Small indirection for testability."""
    import cv2

    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
