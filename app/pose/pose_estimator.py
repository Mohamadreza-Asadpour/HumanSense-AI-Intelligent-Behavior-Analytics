"""Pose estimation backends.

Two interchangeable backends behind one interface:

* :class:`YoloPoseEstimator` (default) — Ultralytics YOLO-pose models run on
  the full frame; natively multi-person, one inference per frame.
* :class:`MediaPipePoseEstimator` — classic MediaPipe Pose (single-person)
  applied to each detected person's crop; more detailed landmarks per person
  but O(N) inferences per frame. Requires the optional ``mediapipe`` install.

Both return 17-keypoint COCO-layout poses in pixel coordinates, matched to
tracked persons when ``tracked_boxes`` is supplied.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import PoseConfig
from app.core.exceptions import ModelLoadError
from app.core.logging import get_logger
from app.detection.detector import Detection
from app.detection.model_manager import ModelManager
from app.pose.geometry import BBox, bbox_iou
from app.pose.landmarks import (
    MEDIAPIPE_TO_COCO,
    NUM_KEYPOINTS,
    PersonPose,
    normalize_keypoints_to_bbox,
)

logger = get_logger("pose")


@dataclass
class PoseEstimationResult:
    poses: list[PersonPose] = field(default_factory=list)
    inference_ms: float = 0.0
    backend: str = ""

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "inference_ms": round(self.inference_ms, 2),
            "poses": [p.to_dict() for p in self.poses],
        }


class BasePoseEstimator(ABC):
    """Abstract pose estimator."""

    @abstractmethod
    def load(self) -> None: ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def estimate(
        self,
        frame: np.ndarray,
        tracked_boxes: list[tuple[BBox, int]] | None = None,
    ) -> PoseEstimationResult:
        """Estimate poses in a BGR frame.

        ``tracked_boxes`` maps detection boxes (x1,y1,x2,y2) to track ids so
        results can be attached to persistent tracks. Unmatched poses get
        track_id = -1.
        """

    def warmup(self) -> None:
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self.estimate(dummy)


class YoloPoseEstimator(BasePoseEstimator):
    """Multi-person pose estimation with an Ultralytics YOLO-pose model."""

    def __init__(self, config: PoseConfig, model_manager: ModelManager | None = None) -> None:
        self._config = config
        self._manager = model_manager
        self._model: Any = None
        self._device = "cpu"

    @property
    def backend(self) -> str:
        return "yolo-pose"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        weights = Path(self._config.weights_dir or "ml/checkpoints") / self._config.model
        model_ref: str | Path = weights if weights.exists() else self._config.model
        if self._manager is not None:
            self._model, self._device = self._manager.load_model(model_ref, task="pose")
        else:
            from app.detection.model_manager import _load_ultralytics_model

            self._model, self._device = _load_ultralytics_model(model_ref, task="pose", device="auto")
        logger.info("Loaded pose model %s on %s", self._config.model, self._device)

    def estimate(
        self,
        frame: np.ndarray,
        tracked_boxes: list[tuple[BBox, int]] | None = None,
    ) -> PoseEstimationResult:
        if self._model is None:
            self.load()
        start = time.perf_counter()
        try:
            results = self._model.predict(  # type: ignore[union-attr]
                source=frame,
                conf=self._config.confidence,
                imgsz=640,
                device=self._device,
                classes=[0],
                verbose=False,
            )
        except Exception as exc:
            raise ModelLoadError(f"YOLO-pose inference failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        poses: list[PersonPose] = []
        if results:
            result = results[0]
            boxes = result.boxes
            keypoints_obj = result.keypoints
            if boxes is not None and len(boxes) > 0 and keypoints_obj is not None:
                xyxy_all = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                kpts_xy = keypoints_obj.xy.cpu().numpy()  # (N, 17, 2) pixels
                kpts_conf = (
                    keypoints_obj.conf.cpu().numpy()
                    if keypoints_obj.conf is not None
                    else np.ones(kpts_xy.shape[:2], dtype=np.float32)
                )
                for i in range(len(xyxy_all)):
                    bbox = tuple(float(v) for v in xyxy_all[i])
                    keypoints = np.column_stack([kpts_xy[i], kpts_conf[i]])
                    poses.append(
                        _build_person_pose(
                            keypoints=keypoints,
                            bbox=bbox,  # type: ignore[arg-type]  # dynamic ML/ORM boundary
                            backend=self.backend,
                            tracked_boxes=tracked_boxes,
                        )
                    )
        return PoseEstimationResult(poses=poses, inference_ms=elapsed_ms, backend=self.backend)


class MediaPipePoseEstimator(BasePoseEstimator):
    """Classic MediaPipe Pose applied per person crop (single-person model)."""

    def __init__(self, config: PoseConfig, model_complexity: int = 1) -> None:
        self._config = config
        self._model_complexity = model_complexity
        self._pose: Any = None
        self._mp: Any = None

    @property
    def backend(self) -> str:
        return "mediapipe"

    @property
    def is_loaded(self) -> bool:
        return self._pose is not None

    def load(self) -> None:
        if self._pose is not None:
            return
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ModelLoadError(
                "mediapipe is not installed. Install the optional backend with:"
                ' pip install "mediapipe>=0.10.14,<0.11" "protobuf>=4.25,<5"'
            ) from exc
        self._mp = mp
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=self._model_complexity,
            min_detection_confidence=self._config.confidence,
        )
        logger.info("Loaded MediaPipe Pose (complexity=%d)", self._model_complexity)

    def estimate(
        self,
        frame: np.ndarray,
        tracked_boxes: list[tuple[BBox, int]] | None = None,
    ) -> PoseEstimationResult:
        if self._pose is None:
            self.load()
        start = time.perf_counter()
        poses: list[PersonPose] = []
        boxes = tracked_boxes or []
        frame_height, frame_width = frame.shape[:2]
        for bbox, track_id in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            x1 = max(0, min(x1, frame_width - 1))
            y1 = max(0, min(y1, frame_height - 1))
            x2 = max(x1 + 1, min(x2, frame_width))
            y2 = max(y1 + 1, min(y2, frame_height))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            result = self._pose.process(rgb)  # type: ignore[union-attr]
            if result.pose_landmarks is None:
                continue
            crop_h, crop_w = crop.shape[:2]
            keypoints = np.zeros((NUM_KEYPOINTS, 3), dtype=float)
            mapped = 0
            for lm_index, coco_index in MEDIAPIPE_TO_COCO.items():
                lm = result.pose_landmarks.landmark[lm_index]
                keypoints[coco_index] = (
                    lm.x * crop_w + x1,
                    lm.y * crop_h + y1,
                    float(lm.visibility),
                )
                mapped += 1
            if mapped == 0:
                continue
            poses.append(
                _build_person_pose(
                    keypoints=keypoints,
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    backend=self.backend,
                    tracked_boxes=tracked_boxes,
                )
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return PoseEstimationResult(poses=poses, inference_ms=elapsed_ms, backend=self.backend)


def create_pose_estimator(config: PoseConfig, model_manager: ModelManager | None = None) -> BasePoseEstimator:
    """Factory selecting the backend from configuration."""
    if config.backend == "mediapipe":
        return MediaPipePoseEstimator(config)
    if config.backend == "none":
        return NoPoseEstimator()
    return YoloPoseEstimator(config, model_manager=model_manager)


class NoPoseEstimator(BasePoseEstimator):
    """Disabled backend: returns no poses (pose-dependent analytics off)."""

    @property
    def backend(self) -> str:
        return "none"

    @property
    def is_loaded(self) -> bool:
        return True

    def load(self) -> None:
        return

    def estimate(
        self,
        frame: np.ndarray,
        tracked_boxes: list[tuple[BBox, int]] | None = None,
    ) -> PoseEstimationResult:
        return PoseEstimationResult(backend=self.backend)


def _build_person_pose(
    keypoints: np.ndarray,
    bbox: BBox,
    backend: str,
    tracked_boxes: list[tuple[BBox, int]] | None,
) -> PersonPose:
    """Attach a track id by IoU-matching the pose box to tracked boxes."""
    track_id = -1
    if tracked_boxes:
        best_iou, best_id = 0.3, -1
        for tbox, tid in tracked_boxes:
            iou = bbox_iou(bbox, tbox)
            if iou > best_iou:
                best_iou, best_id = iou, tid
        track_id = best_id
    pose = PersonPose(
        track_id=track_id,
        keypoints=keypoints,
        bbox=bbox,
        backend=backend,
    )
    pose.keypoints_normalized = normalize_keypoints_to_bbox(keypoints, bbox)
    return pose


def poses_for_detections(result: PoseEstimationResult, detections: list[Detection]) -> int:
    """Count how many poses matched detections (sanity metric)."""
    return sum(1 for p in result.poses if p.track_id >= 0)
