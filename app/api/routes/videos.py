"""Video upload and management routes.

Uploads are validated (extension allowlist, size limit, magic-byte sniff)
and stored with sanitized names. No user-controlled path ever reaches the
filesystem directly.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import cv2
from fastapi import APIRouter, HTTPException, Query, Request, UploadFile, status

from app.api.deps import get_manager, get_repositories, get_settings
from app.api.schemas.schemas import ActionOut, VideoListOut, VideoOut
from app.core.exceptions import UploadError, UploadTooLargeError

router = APIRouter(prefix="/api/v1/videos", tags=["videos"])

MAGIC_SIGNATURES = {
    b"\x00\x00\x00\x18ftyp": "mp4",  # ISO-BMFF / MP4
    b"\x00\x00\x00\x20ftyp": "mp4",
    b"RIFF": "avi",
    b"\x1a\x45\xdf\xa3": "webm",
    b"\x89PNG": None,  # explicitly rejected below
}


def _sniff_format(head: bytes) -> str | None:
    for signature, fmt in MAGIC_SIGNATURES.items():
        if head.startswith(signature):
            return fmt
    # MOV files: ftyp at offset 4
    if head[4:8] == b"ftyp":
        return "mov"
    return None


@router.post("/upload", response_model=VideoOut, status_code=status.HTTP_201_CREATED)
async def upload_video(request: Request, file: UploadFile) -> VideoOut:
    settings = get_settings(request)
    repositories = get_repositories(request)

    original_name = os.path.basename(file.filename or "upload")
    extension = Path(original_name).suffix.lower()
    if extension not in settings.storage.allowed_upload_extensions:
        raise UploadError(
            f"File extension '{extension}' not allowed"
            f" (allowed: {settings.storage.allowed_upload_extensions})"
        )

    max_bytes = settings.storage.max_upload_mb * 1024 * 1024
    uploads_dir = Path(settings.storage.uploads_dir)
    uploads_dir.mkdir(parents=True, exist_ok=True)

    stored_name = f"{uuid.uuid4().hex}{extension}"
    target = uploads_dir / stored_name
    size = 0
    head = b""
    try:
        with target.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                if size == 0:
                    head = chunk[:32]
                size += len(chunk)
                if size > max_bytes:
                    raise UploadTooLargeError(f"Upload exceeds the {settings.storage.max_upload_mb} MB limit")
                out.write(chunk)
    except UploadTooLargeError:
        target.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(UploadTooLargeError.__doc__))
    except OSError as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Storage write failed: {exc}")

    if size == 0:
        target.unlink(missing_ok=True)
        raise UploadError("Uploaded file is empty")

    sniffed = _sniff_format(head)
    if sniffed is None:
        target.unlink(missing_ok=True)
        raise UploadError("File content does not look like a supported video format")

    # Probe metadata; unreadable files are rejected (bytes never hit the DB).
    capture = cv2.VideoCapture(str(target))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    frames = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    readable = capture.isOpened() and width > 0 and height > 0
    capture.release()
    if not readable:
        target.unlink(missing_ok=True)
        raise UploadError("Video could not be decoded by OpenCV (corrupt or unsupported codec)")

    video = repositories.videos.create(
        original_name=original_name,
        stored_name=stored_name,
        path=str(target),
        size_bytes=size,
        width=width,
        height=height,
        fps=fps,
        duration_seconds=frames / fps if fps > 0 else 0.0,
    )
    return VideoOut(
        id=video.id,
        original_name=video.original_name,
        size_bytes=video.size_bytes,
        width=video.width,
        height=video.height,
        fps=video.fps,
        duration_seconds=video.duration_seconds,
        status=video.status,
        error=video.error,
        created_at=video.created_at,
    )


@router.get("", response_model=VideoListOut)
def list_videos(
    request: Request, limit: int = Query(50, le=200), offset: int = Query(0, ge=0)
) -> VideoListOut:
    repositories = get_repositories(request)
    videos, total = repositories.videos.list_videos(limit=limit, offset=offset)
    return VideoListOut(
        videos=[
            VideoOut(
                id=v.id,
                original_name=v.original_name,
                size_bytes=v.size_bytes,
                width=v.width,
                height=v.height,
                fps=v.fps,
                duration_seconds=v.duration_seconds,
                status=v.status,
                error=v.error,
                created_at=v.created_at,
            )
            for v in videos
        ],
        total=total,
    )


@router.get("/{video_id}", response_model=VideoOut)
def get_video(request: Request, video_id: str) -> VideoOut:
    repositories = get_repositories(request)
    video = repositories.videos.get(video_id)
    if video is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Video '{video_id}' not found")
    return VideoOut(
        id=video.id,
        original_name=video.original_name,
        size_bytes=video.size_bytes,
        width=video.width,
        height=video.height,
        fps=video.fps,
        duration_seconds=video.duration_seconds,
        status=video.status,
        error=video.error,
        created_at=video.created_at,
    )


@router.post("/{video_id}/process", response_model=ActionOut)
def process_video(request: Request, video_id: str) -> ActionOut:
    repositories = get_repositories(request)
    manager = get_manager(request)
    video = repositories.videos.get(video_id)
    if video is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Video '{video_id}' not found")
    if not Path(video.path).exists():
        raise HTTPException(status.HTTP_410_GONE, "Stored file missing from disk")
    try:
        manager.process_video(video)
    except Exception as exc:
        repositories.videos.update_status(video_id, "failed", error=str(exc))
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
    repositories.videos.update_status(video_id, "processing")
    return ActionOut(ok=True, camera_id=video_id, action="process", message="video analysis started")


@router.delete("/{video_id}", response_model=ActionOut)
def delete_video(request: Request, video_id: str) -> ActionOut:
    repositories = get_repositories(request)
    video = repositories.videos.delete(video_id)
    if video is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Video '{video_id}' not found")
    try:
        Path(video.path).unlink(missing_ok=True)
    except OSError:
        pass
    return ActionOut(ok=True, camera_id=video_id, action="delete")
