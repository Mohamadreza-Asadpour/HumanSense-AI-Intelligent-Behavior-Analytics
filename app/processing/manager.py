"""Processing manager: registry and lifecycle for all camera processors.

This is the application's runtime hub. API handlers delegate start/stop and
status operations here; heavy work happens inside per-camera worker threads.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from app.activity.classifier import create_activity_classifier
from app.core.config import AppConfig
from app.core.exceptions import CameraNotFoundError, StateError
from app.database.models import CameraModel, VideoModel
from app.database.repositories.analytics_repository import Repositories
from app.detection.detector import BaseDetector
from app.detection.model_manager import ModelManager
from app.detection.yolo_detector import YOLODetector
from app.events.event_bus import EventBus
from app.pose.pose_estimator import create_pose_estimator
from app.processing.persistence import PipelinePersistence
from app.processing.pipeline import FramePipeline
from app.processing.video_processor import VideoProcessor
from app.tracking.tracker import create_tracker

logger = logging.getLogger("humansense.manager")


@dataclass
class DetectionRuntimeConfig:
    """Runtime-adjustable detection settings (updated without restart)."""

    confidence: float | None = None
    iou_threshold: float | None = None


class ProcessingManager:
    """Creates, starts, stops and monitors camera processors."""

    def __init__(
        self,
        settings: AppConfig,
        repositories: Repositories,
        bus: EventBus,
        model_manager: ModelManager | None = None,
    ) -> None:
        self._settings = settings
        self._repos = repositories
        self._bus = bus
        self._models = model_manager or ModelManager(settings.detection.device)
        self._processors: dict[str, VideoProcessor] = {}
        self._lock = threading.RLock()
        self._detection_override = DetectionRuntimeConfig()

    # ------------------------------------------------------------------ #
    # Component factories (also used by examples and tests)
    # ------------------------------------------------------------------ #
    def build_detector(self, detector: BaseDetector | None = None) -> BaseDetector:
        if detector is not None:
            return detector
        config = self._settings.detection.model_copy(deep=True)
        if self._detection_override.confidence is not None:
            config.confidence = self._detection_override.confidence
        if self._detection_override.iou_threshold is not None:
            config.iou_threshold = self._detection_override.iou_threshold
        return YOLODetector(config, model_manager=self._models)

    def build_pipeline(
        self,
        camera_id: str,
        detector: BaseDetector | None = None,
        persistence: PipelinePersistence | None = None,
        session_id: str | None = None,
        source_type: str = "camera",
    ) -> FramePipeline:
        """Assemble a full analysis pipeline (shared model cache)."""
        detector = self.build_detector(detector)
        tracker = create_tracker(self._settings.tracking)
        pose_estimator = create_pose_estimator(self._settings.pose, self._models)
        classifier = create_activity_classifier(self._settings.activity)
        return FramePipeline(
            camera_id=camera_id,
            settings=self._settings,
            bus=self._bus,
            detector=detector,
            tracker=tracker,
            pose_estimator=pose_estimator,
            activity_classifier=classifier,
            persistence=persistence or PipelinePersistence(self._repos),
            session_id=session_id,
            source_type=source_type,
        )

    # ------------------------------------------------------------------ #
    # Camera lifecycle
    # ------------------------------------------------------------------ #
    def start_camera(self, camera: CameraModel) -> ProcessorStatus:
        with self._lock:
            if camera.id in self._processors and self._processors[camera.id].running:
                raise StateError(f"Camera {camera.id} is already running")
            session = self._repos.sessions.start_session(
                camera_id=camera.id,
                video_id=None,
                source_type=camera.source_type,
                config_snapshot={"target_fps": camera.target_fps},
            )
            pipeline = self.build_pipeline(camera.id, session_id=session.id)
            processor = VideoProcessor(
                camera_id=camera.id,
                source=camera.source,
                settings=self._settings,
                bus=self._bus,
                pipeline=pipeline,
            )
            try:
                processor.start()
            except Exception:
                self._repos.sessions.finish_session(session.id, "failed", 0, error="stream open failed")
                raise
            self._processors[camera.id] = processor
            logger.info("Camera %s started (session %s)", camera.id, session.id)
            return ProcessorStatus(camera_id=camera.id, session_id=session.id)

    def stop_camera(self, camera_id: str, status: str = "stopped") -> None:
        with self._lock:
            processor = self._processors.get(camera_id)
            if processor is None or not processor.running:
                raise StateError(f"Camera {camera_id} is not running")
            stats = processor.status()
            processor.stop()
            session = self._active_session(camera_id)
            if session is not None:
                self._repos.sessions.finish_session(session, status, stats.frames_processed)
            del self._processors[camera_id]
            logger.info("Camera %s stopped", camera_id)

    def is_running(self, camera_id: str) -> bool:
        processor = self._processors.get(camera_id)
        return bool(processor and processor.running)

    def get_processor(self, camera_id: str) -> VideoProcessor:
        processor = self._processors.get(camera_id)
        if processor is None:
            raise CameraNotFoundError(f"Camera {camera_id} is not running")
        return processor

    def running_cameras(self) -> list[str]:
        with self._lock:
            return [cid for cid, proc in self._processors.items() if proc.running]

    def camera_status(self, camera_id: str) -> dict:
        processor = self._processors.get(camera_id)
        if processor is None:
            return {"camera_id": camera_id, "running": False, "state": "stopped"}
        return processor.status().to_dict()

    def stop_all(self) -> None:
        with self._lock:
            for camera_id in list(self._processors.keys()):
                try:
                    self.stop_camera(camera_id)
                except Exception:
                    logger.exception("Failed stopping camera %s", camera_id)

    # ------------------------------------------------------------------ #
    # Video file analysis
    # ------------------------------------------------------------------ #
    def process_video(self, video: VideoModel, detector: BaseDetector | None = None) -> str:
        """Start analyzing an uploaded video in a worker thread.

        Returns the processing session id. The video row's status transitions
        processing -> processed/failed when the file ends.
        """
        with self._lock:
            if video.id in self._processors and self._processors[video.id].running:
                raise StateError(f"Video {video.id} is already being processed")
            session = self._repos.sessions.start_session(
                camera_id=None,
                video_id=video.id,
                source_type="file",
                config_snapshot={},
            )
            pipeline = self.build_pipeline(
                f"video:{video.id}",
                detector=detector,
                session_id=session.id,
                source_type="file",
            )
            processor = VideoProcessor(
                camera_id=f"video:{video.id}",
                source=video.path,
                settings=self._settings,
                bus=self._bus,
                pipeline=pipeline,
            )
            self._processors[processor.camera_id] = processor
            processor.start()
            # Completion is watched on a small helper thread.
            watcher = threading.Thread(
                target=self._watch_video,
                args=(video.id, processor.camera_id, session.id),
                daemon=True,
            )
            watcher.start()
            return session.id

    def _watch_video(self, video_id: str, processor_key: str, session_id: str) -> None:
        processor = self._processors.get(processor_key)
        if processor is None:
            return
        health = processor.status().health
        while processor.running and (health or {}).get("state") != "ended":
            if processor.latest_analysis() is None and processor.status().frames_processed == 0:
                pass
            time.sleep(1.0)
            health = processor.status().health or {}
            if health.get("state") == "ended":
                break
        stats = processor.status()
        final_status = "processed" if stats.frames_processed > 0 else "failed"
        self._repos.videos.update_status(video_id, final_status)
        self._repos.sessions.finish_session(
            session_id,
            "completed" if final_status == "processed" else "failed",
            stats.frames_processed,
        )
        try:
            processor.stop()
        except Exception:
            pass
        with self._lock:
            self._processors.pop(processor_key, None)
        logger.info("Video %s processing finished: %s", video_id, final_status)

    # ------------------------------------------------------------------ #
    # Detection runtime config
    # ------------------------------------------------------------------ #
    def update_detection_config(self, confidence: float | None, iou_threshold: float | None) -> dict:
        """Update runtime detection thresholds for FUTURE pipelines.

        Running pipelines keep their loaded models; changes apply on the next
        camera start (documented behavior — models are loaded once).
        """
        if confidence is not None:
            self._detection_override.confidence = confidence
        if iou_threshold is not None:
            self._detection_override.iou_threshold = iou_threshold
        return {
            "confidence": self._detection_override.confidence or self._settings.detection.confidence,
            "iou_threshold": self._detection_override.iou_threshold or self._settings.detection.iou_threshold,
            "applies_to": "newly started cameras",
        }

    def model_stats(self) -> dict:
        return self._models.stats()

    # ------------------------------------------------------------------ #
    def _active_session(self, camera_id: str) -> str | None:
        sessions = self._repos.sessions.list_recent(limit=50)
        for session in sessions:
            if session.camera_id == camera_id and session.status == "running":
                return session.id
        return None

    def shutdown(self) -> None:
        self.stop_all()


@dataclass
class ProcessorStatus:
    camera_id: str
    session_id: str
