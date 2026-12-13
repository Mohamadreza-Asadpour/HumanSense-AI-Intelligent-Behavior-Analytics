"""Detection runtime configuration routes."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.activity.classifier import (
    RuleBasedActivityClassifier,  # noqa: F401
    create_activity_classifier,
)
from app.api.deps import get_manager, get_settings
from app.api.schemas.schemas import DetectionConfigIn, DetectionStatusOut

router = APIRouter(prefix="/api/v1/detection", tags=["detection"])


@router.get("/status", response_model=DetectionStatusOut)
def detection_status(request: Request) -> DetectionStatusOut:
    settings = get_settings(request)
    manager = get_manager(request)
    models = manager.model_stats()
    try:
        classifier = create_activity_classifier(settings.activity)
        classifier_source = classifier.info()["source"]
    except Exception:
        classifier_source = "rule-based"
    return DetectionStatusOut(
        model=settings.detection.model,
        backend_available=True,
        device=models.get("resolved_device", "cpu"),
        confidence=settings.detection.confidence,
        iou_threshold=settings.detection.iou_threshold,
        image_size=settings.detection.image_size,
        tracker=settings.tracking.tracker,
        pose_backend=settings.pose.backend,
        activity_classifier=settings.activity.classifier,
        activity_classifier_source=classifier_source,
        loaded_models=models.get("loaded_models", []),
    )


@router.post("/config")
def update_detection_config(request: Request, payload: DetectionConfigIn) -> dict:
    """Update runtime detection thresholds (applies to newly started cameras)."""
    manager = get_manager(request)
    return manager.update_detection_config(payload.confidence, payload.iou_threshold)
