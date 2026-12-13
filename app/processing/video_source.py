"""Video input subsystem.

Provides an abstract :class:`VideoSource` interface with implementations for
webcams, video files and RTSP/HTTP network cameras, plus
:class:`AsyncVideoSource`, a buffered, threaded wrapper that isolates the
processing pipeline from blocking I/O, monitors stream health and performs
automatic reconnection for network streams.

Design notes
------------
* ``read()`` on an :class:`AsyncVideoSource` never blocks on camera hardware:
  a dedicated reader thread pulls frames and keeps only the freshest frame
  (live mode) or a small bounded queue (sequential mode).
* In live mode, unread frames are dropped (and counted) under overload.
* Network sources automatically reconnect with capped attempts and delay.
* :meth:`close` / :meth:`stop` perform graceful shutdown and release
  camera/file resources deterministically.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from app.core.exceptions import StreamConnectionError, VideoSourceError

logger = logging.getLogger("humansense.video")


@dataclass(slots=True)
class Frame:
    """A single captured video frame."""

    data: np.ndarray  # BGR, HxWx3, uint8
    frame_id: int  # monotonic capture index within the source
    timestamp: float  # time.time() at capture
    source_id: str


# Stream states exposed through the health report and the API.
STATE_IDLE = "idle"
STATE_CONNECTING = "connecting"
STATE_CONNECTED = "connected"
STATE_RECONNECTING = "reconnecting"
STATE_ERROR = "error"
STATE_ENDED = "ended"  # file reached its end (or stream closed cleanly)
STATE_CLOSED = "closed"


@dataclass
class StreamHealth:
    """Operational status of a video source."""

    source_id: str
    state: str = STATE_IDLE
    frames_captured: int = 0
    frames_dropped: int = 0
    capture_fps: float = 0.0
    reconnect_attempts: int = 0
    last_frame_timestamp: float | None = None
    last_error: str | None = None
    width: int = 0
    height: int = 0
    native_fps: float = 0.0
    source_type: str = "unknown"

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "state": self.state,
            "frames_captured": self.frames_captured,
            "frames_dropped": self.frames_dropped,
            "capture_fps": round(self.capture_fps, 2),
            "reconnect_attempts": self.reconnect_attempts,
            "last_frame_timestamp": self.last_frame_timestamp,
            "last_error": self.last_error,
            "width": self.width,
            "height": self.height,
            "native_fps": round(self.native_fps, 2),
            "source_type": self.source_type,
        }


class VideoSource(ABC):
    """Abstract video source interface."""

    def __init__(self, source_id: str) -> None:
        self._source_id = source_id
        self._health = StreamHealth(source_id=source_id, source_type=self.source_type)
        self._lock = threading.Lock()

    @property
    def source_id(self) -> str:
        return self._source_id

    @property
    @abstractmethod
    def source_type(self) -> str: ...

    @property
    @abstractmethod
    def is_live(self) -> bool:
        """True for realtime sources (webcam/network), False for files."""

    @property
    def health(self) -> StreamHealth:
        with self._lock:
            return replace(self._health)

    def _update_health(self, **changes) -> None:
        with self._lock:
            for key, value in changes.items():
                if hasattr(self._health, key):
                    setattr(self._health, key, value)

    @abstractmethod
    def open(self) -> None:
        """Open the source. Raises VideoSourceError if it cannot be opened."""

    @abstractmethod
    def read(self) -> Frame | None:
        """Read the next frame (blocking). None signals end-of-stream/failure."""

    @abstractmethod
    def close(self) -> None:
        """Release resources."""


def _set_rtsp_transport_options(connect_timeout_s: float) -> None:
    """Configure OpenCV FFMPEG capture options for reliable RTSP handling.

    Existing user-provided options are preserved; ours are merged in.
    """
    options = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
    pairs = dict(item.split(";", 1) for item in options.split("|") if ";" in item)
    pairs.setdefault("rtsp_transport", "tcp")
    pairs["timeout"] = str(int(connect_timeout_s * 1_000_000))  # microseconds
    pairs["stimeout"] = str(int(connect_timeout_s * 1_000_000))
    merged = "|".join(f"{key};{value}" for key, value in pairs.items())
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = merged


class _CV2SourceBase(VideoSource):
    """Common OpenCV VideoCapture plumbing."""

    def __init__(self, source_id: str) -> None:
        super().__init__(source_id)
        self._capture: cv2.VideoCapture | None = None
        self._native_fps = 0.0
        self._frame_index = 0

    def _open_capture(self, target: str | int, retries: int = 1, retry_delay: float = 1.0) -> bool:
        for attempt in range(retries + 1):
            capture = cv2.VideoCapture(target)
            if capture.isOpened():
                self._capture = capture
                self._native_fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
                width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self._update_health(
                    state=STATE_CONNECTED,
                    width=width,
                    height=height,
                    native_fps=self._native_fps,
                    last_error=None,
                )
                return True
            capture.release()
            if attempt < retries:
                time.sleep(retry_delay)
        return False

    def _read_frame(self) -> Frame | None:
        if self._capture is None:
            return None
        ok, data = self._capture.read()
        if not ok or data is None:
            return None
        self._frame_index += 1
        timestamp = time.time()
        with self._lock:
            self._health.frames_captured += 1
            self._health.last_frame_timestamp = timestamp
            self._health.state = STATE_CONNECTED
        return Frame(
            data=data,
            frame_id=self._frame_index,
            timestamp=timestamp,
            source_id=self._source_id,
        )

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._update_health(state=STATE_CLOSED)


class FileVideoSource(_CV2SourceBase):
    """Sequential reader for local video files."""

    def __init__(self, path: str | Path, source_id: str | None = None) -> None:
        self._path = Path(path)
        super().__init__(source_id or f"file:{self._path.name}")

    @property
    def source_type(self) -> str:
        return "file"

    @property
    def is_live(self) -> bool:
        return False

    @property
    def frame_count(self) -> int:
        if self._capture is None:
            return 0
        return int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))

    def open(self) -> None:
        if not self._path.exists():
            raise VideoSourceError(f"Video file not found: {self._path}")
        self._update_health(state=STATE_CONNECTING)
        if not self._open_capture(str(self._path), retries=1):
            raise VideoSourceError(f"Could not open video file {self._path} (unsupported codec?)")
        logger.info(
            "Opened file source %s (%sx%s @ %.1ffps)",
            self._path,
            self._health.width,
            self._health.height,
            self._native_fps,
        )

    def read(self) -> Frame | None:
        frame = self._read_frame()
        if frame is None:
            # End of file reached: this is a normal, clean termination.
            self._update_health(state=STATE_ENDED)
            return None
        return frame


class WebcamSource(_CV2SourceBase):
    """Local webcam / capture-device source."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 1280,
        height: int = 720,
        source_id: str | None = None,
    ) -> None:
        super().__init__(source_id or f"webcam:{device_index}")
        self._device_index = device_index
        self._width = width
        self._height = height

    @property
    def source_type(self) -> str:
        return "webcam"

    @property
    def is_live(self) -> bool:
        return True

    def open(self) -> None:
        self._update_health(state=STATE_CONNECTING)
        if not self._open_capture(self._device_index, retries=2, retry_delay=0.5):
            raise VideoSourceError(
                f"Could not open webcam device {self._device_index} (not present or already in use?)"
            )
        # Requested resolution is a hint; actual values may differ by device.
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)  # type: ignore[union-attr]
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)  # type: ignore[union-attr]
        logger.info("Opened webcam %s (%sx%s)", self._source_id, self._health.width, self._health.height)

    def read(self) -> Frame | None:
        frame = self._read_frame()
        if frame is None:
            self._update_health(state=STATE_ERROR, last_error="webcam read failed")
        return frame


class RTSPVideoSource(_CV2SourceBase):
    """IP camera / RTSP (or HTTP) network stream source with reconnect support."""

    def __init__(
        self,
        url: str,
        connect_timeout_s: float = 5.0,
        source_id: str | None = None,
    ) -> None:
        super().__init__(source_id or f"rtsp:{url.split('//')[-1][:48]}")
        if not str(url).startswith(("rtsp://", "http://", "https://", "rtsps://")):
            raise VideoSourceError(f"RTSPVideoSource expects an rtsp/http(s) URL, got: {url!r}")
        self._url = url
        self._connect_timeout_s = connect_timeout_s
        _set_rtsp_transport_options(connect_timeout_s)

    @property
    def source_type(self) -> str:
        return "rtsp"

    @property
    def is_live(self) -> bool:
        return True

    def open(self) -> None:
        self._update_health(state=STATE_CONNECTING)
        if not self._open_capture(self._url, retries=1):
            self._update_health(state=STATE_ERROR, last_error="initial connect failed")
            raise StreamConnectionError(
                f"Could not connect to stream {self._url} within {self._connect_timeout_s}s"
            )
        logger.info(
            "Opened network stream %s (%sx%s)", self._source_id, self._health.width, self._health.height
        )

    def read(self) -> Frame | None:
        frame = self._read_frame()
        if frame is None:
            self._update_health(state=STATE_ERROR, last_error="stream read failed")
        return frame

    def try_reconnect(self) -> bool:
        """Attempt to reopen the network stream once. Returns True on success."""
        self.close()
        self._update_health(state=STATE_RECONNECTING)
        if self._open_capture(self._url, retries=0):
            logger.info("Reconnected to stream %s", self._source_id)
            return True
        self._update_health(state=STATE_ERROR, last_error="reconnect failed")
        return False


class AsyncVideoSource(VideoSource):
    """Threaded, buffered wrapper around any :class:`VideoSource`.

    Live sources keep a single freshest-frame slot: the pipeline always
    analyzes the most recent frame and stale frames are dropped (counted in
    ``frames_dropped``). Sequential sources (files) use a small FIFO so the
    pipeline can process every frame at full speed.

    Network sources are reconnected automatically up to
    ``max_reconnect_attempts`` times (0 = unlimited) with
    ``reconnect_delay_s`` between attempts.
    """

    def __init__(
        self,
        source: VideoSource,
        buffer_size: int = 4,
        reconnect_delay_s: float = 3.0,
        max_reconnect_attempts: int = 0,
        on_state_change: Callable[[str], None] | None = None,
    ) -> None:
        self._source = source
        super().__init__(source.source_id)
        self._buffer_size = max(1, buffer_size)
        self._reconnect_delay_s = reconnect_delay_s
        self._max_reconnect_attempts = max_reconnect_attempts
        self._on_state_change = on_state_change
        self._mode_live = source.is_live

        self._queue: queue.Queue[Frame] = queue.Queue(maxsize=self._buffer_size)
        self._latest: Frame | None = None
        self._latest_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._fps_ema = 0.0
        self._last_capture_ts = 0.0

    @property
    def source_type(self) -> str:
        return self._source.source_type

    @property
    def is_live(self) -> bool:
        return self._mode_live

    @property
    def underlying_source(self) -> VideoSource:
        return self._source

    def _set_state(self, state: str) -> None:
        self._update_health(state=state)
        if self._on_state_change:
            try:
                self._on_state_change(state)
            except Exception:
                logger.exception("on_state_change callback failed")

    def open(self) -> None:
        if self._thread is not None:
            raise VideoSourceError(f"Source {self._source_id} is already running")
        self._source.open()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"reader-{self._source_id}",
            daemon=True,
        )
        self._thread.start()

    def read(self, timeout: float = 1.0) -> Frame | None:
        """Fetch the next frame without blocking on hardware.

        Returns None when no frame is available within ``timeout`` (live mode)
        or when the stream has ended.
        """
        if self._mode_live:
            with self._latest_lock:
                frame, self._latest = self._latest, None
            return frame
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self, timeout: float = 3.0) -> None:
        """Signal the reader to exit and release resources (graceful)."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
        # Drain any queued frames so references are released promptly.
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        with self._latest_lock:
            self._latest = None
        self._source.close()
        self._update_health(state=STATE_CLOSED)
        logger.info("Stopped source %s", self._source_id)

    # Alias for API symmetry with VideoSource.close().
    def close(self) -> None:
        self.stop()

    # ------------------------------------------------------------------ #
    # Reader thread
    # ------------------------------------------------------------------ #
    def _reader_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            try:
                frame = self._source.read()
            except Exception as exc:
                logger.exception("Reader error on %s", self._source_id)
                self._update_health(last_error=str(exc))
                frame = None

            if frame is not None:
                consecutive_failures = 0
                self._track_fps(frame.timestamp)
                self._deliver(frame)
                continue

            if self._stop_event.is_set():
                break

            health = self._source.health
            ended = health.state == STATE_ENDED
            network = self._source.source_type in {"rtsp", "webcam"}

            if ended or not isinstance(self._source, RTSPVideoSource):
                if self._mode_live and not ended:
                    # A webcam hiccup: brief pause and retry.
                    self._set_state(STATE_ERROR)
                    self._stop_event.wait(0.2)
                    continue
                self._set_state(STATE_ENDED if ended else STATE_ERROR)
                break

            # RTSP/network path: reconnect with capped attempts.
            attempts = self._health.reconnect_attempts + 1
            if 0 < self._max_reconnect_attempts < attempts:
                logger.error(
                    "Stream %s reconnect limit (%d) reached",
                    self._source_id,
                    self._max_reconnect_attempts,
                )
                self._set_state(STATE_ERROR)
                break
            self._update_health(reconnect_attempts=attempts)
            self._set_state(STATE_RECONNECTING)
            logger.warning(
                "Stream %s lost; reconnect attempt %d in %.1fs",
                self._source_id,
                attempts,
                self._reconnect_delay_s,
            )
            if self._stop_event.wait(self._reconnect_delay_s):
                break
            if not self._source.try_reconnect():
                continue
            self._set_state(STATE_CONNECTED)

    def _track_fps(self, timestamp: float) -> None:
        if self._last_capture_ts > 0:
            interval = max(timestamp - self._last_capture_ts, 1e-6)
            instant = 1.0 / interval
            self._fps_ema = 0.2 * instant + 0.8 * self._fps_ema
            self._update_health(capture_fps=self._fps_ema)
        self._last_capture_ts = timestamp

    def _deliver(self, frame: Frame) -> None:
        if self._mode_live:
            with self._latest_lock:
                if self._latest is not None:
                    with self._lock:
                        self._health.frames_dropped += 1
                self._latest = frame
        else:
            # Sequential (file) mode: BLOCKING put with backpressure so the
            # reader never drops frames — offline analysis processes every
            # frame, just slower than wall-clock if the CPU is the limit.
            while not self._stop_event.is_set():
                try:
                    self._queue.put(frame, timeout=0.5)
                    return
                except queue.Full:
                    continue

    @property
    def health(self) -> StreamHealth:
        base = self._source.health
        with self._lock:
            buffered = replace(base)
            buffered.frames_dropped += self._health.frames_dropped
            buffered.capture_fps = self._health.capture_fps
            buffered.reconnect_attempts = self._health.reconnect_attempts
            buffered.state = base.state if base.state != STATE_IDLE else "running"
        return buffered


def create_source(
    source: str | int,
    *,
    width: int = 1280,
    height: int = 720,
    connect_timeout_s: float = 5.0,
) -> VideoSource:
    """Factory: build the right :class:`VideoSource` from a source string.

    * int / numeric string -> webcam device index
    * ``rtsp://`` / ``http(s)://`` / ``rtsps://`` -> network stream
    * anything else -> local video file path
    """
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        return WebcamSource(device_index=int(source), width=width, height=height)
    text = str(source)
    if text.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return RTSPVideoSource(text, connect_timeout_s=connect_timeout_s)
    if text.startswith("file://"):
        text = text[len("file://") :]
    return FileVideoSource(text)
