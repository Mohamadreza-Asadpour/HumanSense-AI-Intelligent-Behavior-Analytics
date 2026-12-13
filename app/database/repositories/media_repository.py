"""Camera and video repositories."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from app.database.models import CameraModel, VideoModel


class CameraRepository:
    def __init__(self, db: Any) -> None:
        self._db = db

    def list_cameras(self) -> list[CameraModel]:
        with self._db.session() as session:
            return list(session.scalars(select(CameraModel).order_by(CameraModel.created_at)).all())

    def get(self, camera_id: str) -> CameraModel | None:
        with self._db.session() as session:
            return session.get(CameraModel, camera_id)

    def create(
        self,
        camera_id: str,
        source: str,
        name: str = "",
        target_fps: float = 10.0,
        enabled: bool = True,
        config: dict | None = None,
    ) -> CameraModel:
        if self.get(camera_id) is not None:
            from app.core.exceptions import StateError

            raise StateError(f"Camera '{camera_id}' already exists")
        source_type = _classify_source(source)
        with self._db.session() as session:
            model = CameraModel(
                id=camera_id,
                name=name or camera_id,
                source=source,
                source_type=source_type,
                enabled=enabled,
                target_fps=target_fps,
                config_json=config or {},
            )
            session.add(model)
            session.flush()
            session.refresh(model)
            return model

    def update(self, camera_id: str, **fields) -> CameraModel | None:
        allowed = {"name", "enabled", "target_fps", "config_json"}
        with self._db.session() as session:
            model = session.get(CameraModel, camera_id)
            if model is None:
                return None
            for key, value in fields.items():
                if key in allowed:
                    setattr(model, key, value)
            session.flush()
            session.refresh(model)
            return model

    def delete(self, camera_id: str) -> bool:
        with self._db.session() as session:
            model = session.get(CameraModel, camera_id)
            if model is None:
                return False
            session.delete(model)
            return True


class VideoRepository:
    def __init__(self, db: Any) -> None:
        self._db = db

    def list_videos(self, limit: int = 100, offset: int = 0) -> tuple[list[VideoModel], int]:
        with self._db.session() as session:
            total = len(list(session.scalars(select(VideoModel.id)).all()))
            rows = session.scalars(
                select(VideoModel).order_by(VideoModel.created_at.desc()).limit(limit).offset(offset)
            ).all()
            return list(rows), total

    def get(self, video_id: str) -> VideoModel | None:
        with self._db.session() as session:
            return session.get(VideoModel, video_id)

    def create(
        self,
        *,
        original_name: str,
        stored_name: str,
        path: str,
        size_bytes: int,
        width: int = 0,
        height: int = 0,
        fps: float = 0.0,
        duration_seconds: float = 0.0,
        status: str = "uploaded",
    ) -> VideoModel:
        with self._db.session() as session:
            model = VideoModel(
                original_name=original_name,
                stored_name=stored_name,
                path=path,
                size_bytes=size_bytes,
                width=width,
                height=height,
                fps=fps,
                duration_seconds=duration_seconds,
                status=status,
            )
            session.add(model)
            session.flush()
            session.refresh(model)
            return model

    def update_status(self, video_id: str, status: str, error: str | None = None) -> VideoModel | None:
        with self._db.session() as session:
            model = session.get(VideoModel, video_id)
            if model is None:
                return None
            model.status = status
            model.error = error
            session.flush()
            session.refresh(model)
            return model

    def delete(self, video_id: str) -> VideoModel | None:
        with self._db.session() as session:
            model = session.get(VideoModel, video_id)
            if model is None:
                return None
            session.delete(model)
            return model


def _classify_source(source: str) -> str:
    if source.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return "rtsp"
    if source.isdigit():
        return "webcam"
    return "file"
