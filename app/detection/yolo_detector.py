"""YOLO-based person detector built on Ultralytics.

Wraps any Ultralytics detection model (default ``yolo11n.pt``), filtering to
the COCO person class. Works on CPU by default; CUDA/MPS are selected only
when the user asks for them and the hardware is present.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import DetectionConfig, resolve_model_path
from app.core.exceptions import ModelLoadError
from app.core.logging import get_logger
from app.detection.detector import BaseDetector, Detection, DetectionResult
from app.detection.model_manager import ModelManager, _load_ultralytics_model

logger = get_logger("detection")


class YOLODetector(BaseDetector):
    """Person detector on top of an Ultralytics YOLO model."""

    def __init__(
        self,
        config: DetectionConfig,
        model_manager: ModelManager | None = None,
    ) -> None:
        self._config = config
        self._manager = model_manager
        self._model: Any = None
        self._device = "cpu"

    @property
    def model_name(self) -> str:  # type: ignore[override]  # dynamic ML/ORM boundary
        return self._config.model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        weights = resolve_model_path(self._config.weights_dir, self._config.model)
        if weights.exists():
            model_ref: str | Path = weights
        else:
            # Allow Ultralytics' built-in auto-download for well-known names
            # (requires network on first use; documented in docs/MODELS.md).
            logger.warning(
                "Weights %s not found locally; falling back to Ultralytics auto-download for '%s'",
                weights,
                self._config.model,
            )
            model_ref = self._config.model
        if self._manager is not None:
            self._model, self._device = self._manager.load_model(model_ref, task="detect")
        else:
            self._model, self._device = _load_ultralytics_model(
                model_ref, task="detect", device=self._config.device
            )
        logger.info(
            "Loaded detection model %s on device=%s (conf=%.2f iou=%.2f imgsz=%d)",
            self._config.model,
            self._device,
            self._config.confidence,
            self._config.iou_threshold,
            self._config.image_size,
        )

    def detect(self, frame: np.ndarray) -> DetectionResult:
        if self._model is None:
            self.load()
        height, width = frame.shape[:2]
        start = time.perf_counter()
        try:
            results = self._model.predict(  # type: ignore[union-attr]
                source=frame,
                conf=self._config.confidence,
                iou=self._config.iou_threshold,
                imgsz=self._config.image_size,
                device=self._device,
                classes=[0],  # COCO person
                verbose=False,
            )
        except Exception as exc:
            raise ModelLoadError(f"YOLO inference failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        detections: list[Detection] = []
        if results:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].tolist()
                conf = float(boxes.conf[i])
                detections.append(
                    Detection(
                        bbox=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                        confidence=conf,
                        class_id=0,
                        class_name="person",
                    )
                )
        return DetectionResult(
            detections=detections,
            inference_ms=elapsed_ms,
            frame_width=width,
            frame_height=height,
            model_name=self._config.model,
        )
