"""Temporal sequence management for per-track activity windows."""

from __future__ import annotations

from collections import deque

import numpy as np

from app.activity.feature_extractor import INPUT_DIM, clip_window


class SequenceBuilder:
    """Maintains rolling feature windows per track id.

    The builder accumulates one feature row per analyzed frame and exposes a
    window once ``sequence_length`` rows are available. Classification runs
    every ``stride`` frames to bound compute cost.
    """

    def __init__(self, sequence_length: int, stride: int = 1) -> None:
        if sequence_length < 4:
            raise ValueError("sequence_length must be >= 4")
        self._length = sequence_length
        self._stride = max(1, stride)
        self._buffers: dict[int, deque[np.ndarray]] = {}
        self._frames_since_classify: dict[int, int] = {}

    @property
    def sequence_length(self) -> int:
        return self._length

    def push(self, track_id: int, features: np.ndarray) -> None:
        if features.shape != (INPUT_DIM,):
            raise ValueError(f"feature row must have shape ({INPUT_DIM},)")
        buffer = self._buffers.get(track_id)
        if buffer is None:
            buffer = deque(maxlen=self._length)
            self._buffers[track_id] = buffer
            self._frames_since_classify[track_id] = 0
        buffer.append(features)
        self._frames_since_classify[track_id] += 1

    def is_ready(self, track_id: int) -> bool:
        buffer = self._buffers.get(track_id)
        if buffer is None or len(buffer) < self._length:
            return False
        return self._frames_since_classify[track_id] >= self._stride

    def build(self, track_id: int) -> np.ndarray:
        """Return a (1, T, F) batch (padded by repeating the oldest row if
        the track has fewer than T samples)."""
        buffer = self._buffers.get(track_id)
        if buffer is None or not buffer:
            raise KeyError(f"no sequence for track {track_id}")
        window = np.stack(list(buffer), axis=0)
        return clip_window(window, self._length)[np.newaxis, ...]

    def mark_classified(self, track_id: int) -> None:
        self._frames_since_classify[track_id] = 0

    def discard(self, track_id: int) -> None:
        """Forget a track (called when a track expires)."""
        self._buffers.pop(track_id, None)
        self._frames_since_classify.pop(track_id, None)

    def tracked_ids(self) -> list[int]:
        return list(self._buffers.keys())

    def reset(self) -> None:
        self._buffers.clear()
        self._frames_since_classify.clear()


class ActivityLabelTracker:
    """Per-track activity label history with majority smoothing."""

    def __init__(self, smoothing_window: int = 5) -> None:
        self._window = max(1, smoothing_window)
        self._history: dict[int, list[str]] = {}

    def push(self, track_id: int, label: str) -> None:
        history = self._history.setdefault(track_id, [])
        history.append(label)
        if len(history) > 100:
            del history[: len(history) - 100]

    def smoothed(self, track_id: int) -> str | None:
        history = self._history.get(track_id)
        if not history:
            return None
        recent = history[-self._window :]
        return max(set(recent), key=recent.count)

    def previous_stable(self, track_id: int) -> str | None:
        """The label held before the most recent change (transition source)."""
        history = self._history.get(track_id)
        if len(history) < 2:  # type: ignore[arg-type]
            return None
        current = history[-1]  # type: ignore[index]
        for label in reversed(history[:-1]):  # type: ignore[index]
            if label != current:
                return label
        return None

    def discard(self, track_id: int) -> None:
        self._history.pop(track_id, None)

    def reset(self) -> None:
        self._history.clear()
