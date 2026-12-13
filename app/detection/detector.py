"""Human detection interfaces and the deterministic mock detector.

The mock detector produces scripted, deterministic boxes so tests and
demos can run without downloading model weights or touching hardware.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from app.core.exceptions import InferenceError, ModelLoadError


@dataclass(slots=True)
class Detection:
    """One detected person in a frame (pixel coordinates)."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int = 0
    class_name: str = "person"

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def aspect_ratio(self) -> float:
        """width / height (>=1 means wider than tall)."""
        h = max(self.height, 1e-6)
        return self.width / h

    def to_dict(self) -> dict:
        return {
            "bbox": [round(v, 1) for v in self.bbox],
            "confidence": round(self.confidence, 4),
            "class_name": self.class_name,
        }


@dataclass
class DetectionResult:
    """All detections for one frame plus inference timing."""

    detections: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0
    frame_width: int = 0
    frame_height: int = 0
    model_name: str = ""

    def to_dict(self) -> dict:
        return {
            "detections": [d.to_dict() for d in self.detections],
            "inference_ms": round(self.inference_ms, 2),
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "model_name": self.model_name,
        }


class BaseDetector(ABC):
    """Abstract person detector."""

    model_name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """Prepare the model. May be lazy; must be idempotent."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Detect people in a BGR frame."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    def warmup(self, width: int = 640, height: int = 480) -> None:
        """Run one dummy inference to trigger lazy allocations."""
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        self.detect(dummy)


class MockDetector(BaseDetector):
    """Deterministic, weight-free detector for tests and offline demos.

    Produces ``num_people`` boxes that drift horizontally across the frame
    with each call, following a fixed pseudo-random-free schedule, so
    pipelines can be exercised end-to-end on any machine.
    """

    model_name = "mock"

    def __init__(
        self,
        num_people: int = 2,
        confidence: float = 0.9,
        frame_size: tuple[int, int] = (960, 540),
        drift_px: float = 6.0,
    ) -> None:
        self._num_people = num_people
        self._confidence = confidence
        self._frame_size = frame_size
        self._drift = drift_px
        self._calls = 0
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def detect(self, frame: np.ndarray) -> DetectionResult:
        start = time.perf_counter()
        height, width = frame.shape[:2]
        detections: list[Detection] = []
        person_h = height * 0.55
        person_w = person_h * 0.3
        for i in range(self._num_people):
            base_x = width * (i + 1) / (self._num_people + 1)
            # Deterministic drift: people alternate direction, like walking.
            direction = 1 if i % 2 == 0 else -1
            offset = direction * self._drift * self._calls
            # Wrap around the frame.
            x_center = (base_x + offset) % width
            x1 = float(np.clip(x_center - person_w / 2, 0, width - person_w))
            y1 = float(height - person_h - height * 0.05)
            detections.append(
                Detection(
                    bbox=(x1, y1, x1 + person_w, y1 + person_h),
                    confidence=self._confidence,
                )
            )
        self._calls += 1
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return DetectionResult(
            detections=detections,
            inference_ms=elapsed_ms,
            frame_width=width,
            frame_height=height,
            model_name=self.model_name,
        )


class ScriptedDetector(BaseDetector):
    """Returns a pre-defined sequence of detection results (tests)."""

    model_name = "scripted"

    def __init__(self, results: list[list[Detection]]) -> None:
        self._results = results
        self._index = 0
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def detect(self, frame: np.ndarray) -> DetectionResult:
        if self._index >= len(self._results):
            boxes: list[Detection] = []
        else:
            boxes = self._results[self._index]
        self._index += 1
        return DetectionResult(
            detections=boxes,
            inference_ms=0.5,
            frame_width=frame.shape[1] if frame.ndim == 3 else 0,
            frame_height=frame.shape[0] if frame.ndim == 3 else 0,
            model_name=self.model_name,
        )


def raise_model_load_error(message: str) -> None:
    """Helper raising a fully-described ModelLoadError."""
    raise ModelLoadError(message)


def validate_inference_frame(frame: np.ndarray) -> None:
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        raise InferenceError("Detector expected a BGR image array (HxWx3)")
