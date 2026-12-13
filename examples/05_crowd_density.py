"""Example 5 — crowd density monitoring with zones."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from app.core.config import load_settings
from app.crowd.density_analyzer import CrowdDensityAnalyzer
from app.detection.yolo_detector import YOLODetector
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
    crowd = CrowdDensityAnalyzer(settings.crowd, "example")
    tracker = TrackManager(settings.tracking, tracker=create_tracker(settings.tracking))
    source = create_source(args.source)
    source.open()
    fps = 0.0
    while True:
        frame = source.read()
        if frame is None:
            break
        result = detector.detect(frame.data)
        tracks = tracker.update(result.detections, frame.frame_id, frame.timestamp)
        snapshot = crowd.analyze(tracks, frame.timestamp)
        instant = 1.0 / max(result.inference_ms / 1000, 1e-6)
        fps = 0.2 * instant + 0.8 * fps
        overlay(frame.data, [
            f"count: {snapshot.total_count} level: {snapshot.overall_level} | zones: {[(z.zone_id, z.person_count) for z in snapshot.zones]}",
        ] + [f"  person conf={d.confidence:.2f}" for d in result.detections[:4]])
        cv2.rectangle(frame.data, (0, 0), (frame.data.shape[1], 120), (0, 0, 0), -1)
        zones_txt = ", ".join(f"{z.zone_id}:{z.person_count}" for z in snapshot.zones)
        overlay(frame.data, [
            f"count: {snapshot.total_count} level: {snapshot.overall_level}",
            f"zones: {zones_txt}",
        ])
        if show_or_save(frame.data, "detection", args.show):
            break
        if frame.frame_id >= args.max_frames:
            break
    source.close()


if __name__ == "__main__":
    main()
