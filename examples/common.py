"""Shared CLI helpers for the examples."""

from __future__ import annotations

import argparse

import cv2


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", default="0",
                        help="webcam index, video file path or rtsp:// URL")
    parser.add_argument("--config", default="", help="YAML config overrides")
    parser.add_argument("--show", action="store_true", help="display annotated video")
    parser.add_argument("--max-frames", type=int, default=600)
    return parser


def overlay(frame, lines):
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (12, 26 + 22 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)
    return frame


def show_or_save(frame, window: str, show: bool) -> bool:
    if not show:
        return False
    cv2.imshow(window, frame)
    return cv2.waitKey(1) & 0xFF == ord("q")
