"""Example 6 — activity recognition (rule baseline or trained LSTM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from app.activity.classifier import create_activity_classifier
from app.activity.feature_extractor import PoseFeatureExtractor
from app.activity.sequence_builder import ActivityLabelTracker, SequenceBuilder
from app.core.config import load_settings
from app.detection.yolo_detector import YOLODetector
from app.pose.pose_estimator import create_pose_estimator
from app.processing.video_source import create_source
from app.tracking.track_manager import TrackManager
from app.tracking.tracker import create_tracker
from examples.common import base_parser, overlay, show_or_save


def main():
    args = base_parser("Human detection demo").parse_args()
    settings = load_settings(overrides={"detection": {"device": "cpu"}}) if not args.config \
        else load_settings(config_dir=str(Path(args.config)).parent)
    detector = YOLODetector(settings.detection)
    detector.load()
    pose = create_pose_estimator(settings.pose)
    pose.load()
    classifier = create_activity_classifier(settings.activity)
    print(f"classifier: {classifier.info()}")
    seq = SequenceBuilder(settings.activity.sequence_length, settings.activity.sequence_stride)
    labels = ActivityLabelTracker(settings.activity.smoothing_window)
    extractor = PoseFeatureExtractor()
    tracks_mgr = TrackManager(settings.tracking, tracker=create_tracker(settings.tracking))
    source = create_source(args.source)
    source.open()
    fps = 0.0
    while True:
        frame = source.read()
        if frame is None:
            break
        result = detector.detect(frame.data)
        tracks = tracks_mgr.update(result.detections, frame.frame_id, frame.timestamp)
        pose_result = pose.estimate(frame.data, [(t.bbox, t.track_id) for t in tracks]) if tracks else None
        pose_map = {p.track_id: p for p in pose_result.poses} if pose_result else {}
        activities = {}
        for t in tracks:
            p = pose_map.get(t.track_id)
            if p is None:
                continue
            prev = t.extra.get("last_pose")
            feats = extractor.extract(p, frame.data.shape[1], frame.data.shape[0], prev)
            t.extra["last_pose"] = p
            seq.push(t.track_id, feats)
            if seq.is_ready(t.track_id):
                pred = classifier.classify(seq.build(t.track_id)[0])
                seq.mark_classified(t.track_id)
                labels.push(t.track_id, pred.label)
            activities[t.track_id] = labels.smoothed(t.track_id)
        instant = 1.0 / max(result.inference_ms / 1000, 1e-6)
        fps = 0.2 * instant + 0.8 * fps
        overlay(frame.data, [
            f"activities: {activities} | pose: {result.inference_ms:.0f} ms",
        ] + [f"  person conf={d.confidence:.2f}" for d in result.detections[:4]])
        cv2.rectangle(frame.data, (0, 0), (frame.data.shape[1], 120), (0, 0, 0), -1)
        overlay(frame.data, [
            f"activities: {activities} | pose: {result.inference_ms:.0f} ms",
        ])
        if show_or_save(frame.data, "detection", args.show):
            break
        if frame.frame_id >= args.max_frames:
            break
    source.close()


if __name__ == "__main__":
    main()
