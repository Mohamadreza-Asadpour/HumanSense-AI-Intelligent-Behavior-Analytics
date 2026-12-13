"""Example 2 — multi-person tracking with persistent IDs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from app.core.config import load_settings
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
    detector.warmup()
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
        instant = 1.0 / max(result.inference_ms / 1000, 1e-6)
        fps = 0.2 * instant + 0.8 * fps
        overlay(frame.data, [
            f"tracks: {[t.track_id for t in tracks]} | detect: {result.inference_ms:.0f} ms | ~{fps:.1f} fps",
        ])
        cv2.rectangle(frame.data, (0, 0), (frame.data.shape[1], 120), (0, 0, 0), -1)
        overlay(frame.data, [
            f"people: {len(result.detections)} | detect: {result.inference_ms:.0f} ms | ~{fps:.1f} fps",
        ])
        if show_or_save(frame.data, "detection", args.show):
            break
        if frame.frame_id >= args.max_frames:
            break
    source.close()


if __name__ == "__main__":
    main()
