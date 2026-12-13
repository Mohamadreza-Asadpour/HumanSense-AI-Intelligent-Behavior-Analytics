"""Live-frame annotation: boxes, track ids, activity labels, pose skeletons
and zone overlays. Built on supervision's annotators."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import supervision as sv

from app.pose.landmarks import SKELETON_EDGES, PersonPose
from app.tracking.track_manager import TrackedPerson

FALLBACK_ACTIVITY = "unknown"


def build_detections(
    tracks: Sequence[TrackedPerson],
) -> sv.Detections:
    if not tracks:
        return sv.Detections.empty()
    xyxy = np.array([t.bbox for t in tracks], dtype=np.float32)
    confidence = np.array([t.confidence for t in tracks], dtype=np.float32)
    class_id = np.zeros(len(tracks), dtype=int)
    tracker_id = np.array([t.track_id for t in tracks], dtype=int)
    return sv.Detections(
        xyxy=xyxy,
        confidence=confidence,
        class_id=class_id,
        tracker_id=tracker_id,
    )


def annotate_frame(
    frame: np.ndarray,
    tracks: Sequence[TrackedPerson],
    poses: Sequence[PersonPose],
    zones: Sequence[tuple[str, list[list[float]]]] | None = None,
    show_pose: bool = True,
    *,
    status_text: str = "",
) -> np.ndarray:
    """Return an annotated copy of the frame for the live view."""
    annotated = frame.copy()
    if zones:
        for zone_id, polygon in zones:
            points = np.array(polygon, dtype=np.int32)
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [points], (60, 40, 170))
            annotated = cv2.addWeighted(overlay, 0.18, annotated, 0.82, 0)
            cv2.polylines(annotated, [points], True, (60, 40, 170), 2)
            if polygon:
                x, y = int(polygon[0][0]), max(int(polygon[0][1]) - 8, 14)
                cv2.putText(annotated, zone_id, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 40, 170), 2)

    pose_by_track = {p.track_id: p for p in poses if p.track_id >= 0}

    detections = build_detections(tracks)
    if len(detections) > 0:
        box_annotator = sv.BoxAnnotator(color_lookup=sv.ColorLookup.TRACK)
        annotated = box_annotator.annotate(scene=annotated, detections=detections)
        labels = []
        for track in tracks:
            pose = pose_by_track.get(track.track_id)
            activity = (
                (pose and track.extra.get("activity")) or track.extra.get("activity") or FALLBACK_ACTIVITY
            )
            fall_state = track.extra.get("fall_state", "")
            suffix = f" [{fall_state}]" if fall_state else ""
            labels.append(f"#{track.track_id} {activity}{suffix}")
        label_annotator = sv.LabelAnnotator(color_lookup=sv.ColorLookup.TRACK, text_scale=0.45)
        annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

    if show_pose and poses:
        vertex_annotator = sv.VertexAnnotator(color=sv.Color(r=80, g=220, b=255), radius=3)
        for pose in poses:
            visible = pose.keypoints[pose.keypoints[:, 2] >= 0.3]
            if len(visible) == 0:
                continue
            key_points = sv.KeyPoints(
                xy=visible[np.newaxis, :, :2],  # (1, m, 2)
                keypoint_confidence=visible[np.newaxis, :, 2],  # (1, m)
                class_id=np.zeros(1, dtype=int),
            )
            annotated = vertex_annotator.annotate(annotated, key_points)
            _draw_skeleton(annotated, pose)

    if status_text:
        cv2.putText(
            annotated,
            status_text,
            (12, annotated.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            2,
        )
    return annotated


def _draw_skeleton(frame: np.ndarray, pose: PersonPose) -> None:
    for a, b in SKELETON_EDGES:
        pa, pb = pose.point(a, 0.3), pose.point(b, 0.3)
        if pa and pb:
            cv2.line(
                frame,
                (int(pa[0]), int(pa[1])),
                (int(pb[0]), int(pb[1])),
                (255, 190, 60),
                2,
            )


def save_snapshot(frame: np.ndarray, path: str, quality: int = 80) -> str:
    """Persist a snapshot JPEG; returns the path on success."""
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return path
