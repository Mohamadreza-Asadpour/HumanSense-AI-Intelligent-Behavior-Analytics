"""Camera management routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Request, status

from app.api.deps import get_manager, get_repositories
from app.api.schemas.schemas import (
    ActionOut,
    CameraCreate,
    CameraListOut,
    CameraOut,
    CameraUpdate,
)
from app.core.exceptions import HumanSenseError

router = APIRouter(prefix="/api/v1/cameras", tags=["cameras"])


def _camera_out(camera, manager) -> CameraOut:
    return CameraOut(
        id=camera.id,
        name=camera.name,
        source=camera.source,
        source_type=camera.source_type,
        enabled=camera.enabled,
        target_fps=camera.target_fps,
        created_at=camera.created_at,
        running=manager.is_running(camera.id),
        status=manager.camera_status(camera.id) if manager.is_running(camera.id) else None,
    )


@router.get("", response_model=CameraListOut)
def list_cameras(request: Request) -> CameraListOut:
    repositories = get_repositories(request)
    manager = get_manager(request)
    cameras = repositories.cameras.list_cameras()
    return CameraListOut(
        cameras=[_camera_out(c, manager) for c in cameras],
        total=len(cameras),
    )


@router.post("", response_model=CameraOut, status_code=status.HTTP_201_CREATED)
def create_camera(request: Request, payload: CameraCreate) -> CameraOut:
    repositories = get_repositories(request)
    manager = get_manager(request)
    camera_id = payload.id or f"cam_{uuid.uuid4().hex[:8]}"
    if repositories.cameras.get(camera_id) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Camera '{camera_id}' already exists")
    camera = repositories.cameras.create(
        camera_id=camera_id,
        source=payload.source,
        name=payload.name,
        target_fps=payload.target_fps,
        enabled=payload.enabled,
        config=payload.config,
    )
    return _camera_out(camera, manager)


@router.get("/{camera_id}", response_model=CameraOut)
def get_camera(request: Request, camera_id: str) -> CameraOut:
    repositories = get_repositories(request)
    manager = get_manager(request)
    camera = repositories.cameras.get(camera_id)
    if camera is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Camera '{camera_id}' not found")
    return _camera_out(camera, manager)


@router.patch("/{camera_id}", response_model=CameraOut)
def update_camera(request: Request, camera_id: str, payload: CameraUpdate) -> CameraOut:
    repositories = get_repositories(request)
    manager = get_manager(request)
    updates = payload.model_dump(exclude_none=True)
    camera = repositories.cameras.update(camera_id, **updates)
    if camera is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Camera '{camera_id}' not found")
    return _camera_out(camera, manager)


@router.delete("/{camera_id}", response_model=ActionOut)
def delete_camera(request: Request, camera_id: str) -> ActionOut:
    repositories = get_repositories(request)
    manager = get_manager(request)
    if repositories.cameras.get(camera_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Camera '{camera_id}' not found")
    if manager.is_running(camera_id):
        manager.stop_camera(camera_id)
    repositories.cameras.delete(camera_id)
    return ActionOut(ok=True, camera_id=camera_id, action="delete")


@router.post("/{camera_id}/start", response_model=ActionOut)
def start_camera(request: Request, camera_id: str) -> ActionOut:
    repositories = get_repositories(request)
    manager = get_manager(request)
    camera = repositories.cameras.get(camera_id)
    if camera is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Camera '{camera_id}' not found")
    try:
        manager.start_camera(camera)
    except HumanSenseError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc
    return ActionOut(ok=True, camera_id=camera_id, action="start", message="processing started")


@router.post("/{camera_id}/stop", response_model=ActionOut)
def stop_camera(request: Request, camera_id: str) -> ActionOut:
    manager = get_manager(request)
    try:
        manager.stop_camera(camera_id)
    except HumanSenseError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc
    return ActionOut(ok=True, camera_id=camera_id, action="stop", message="processing stopped")
