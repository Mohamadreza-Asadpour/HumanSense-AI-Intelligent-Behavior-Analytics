"""WebSocket endpoints.

* ``/ws/live?camera=<id>`` — annotated live frames (JPEG + analysis JSON).
* ``/ws/events`` — real-time event stream (all cameras).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import queue
import time

import cv2
from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from app.api.deps import get_bus, get_manager, get_settings
from app.events.event_bus import AsyncQueueBridge

router = APIRouter(tags=["websocket"])


@router.websocket("/ws/live")
async def ws_live(websocket: WebSocket, camera: str = Query(...)) -> None:
    settings = get_settings(websocket.app)
    manager = get_manager(websocket.app)
    if not manager.is_running(camera):
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "error",
                "message": f"Camera '{camera}' is not running; start it first.",
            }
        )
        await websocket.close(code=4404)
        return

    processor = manager.get_processor(camera)
    await websocket.accept()
    await websocket.send_json({"type": "connected", "camera_id": camera})

    sub_id, frame_queue = processor.subscribe_frames()
    send_interval = settings.processing.live_frame_interval_ms / 1000.0
    last_sent = 0.0
    try:
        while True:
            try:
                analysis = await asyncio.to_thread(frame_queue.get, True, 1.0)
            except queue.Empty:
                # Keepalive while idle; also lets us detect client disconnects.
                await websocket.send_json({"type": "heartbeat", "timestamp": time.time()})
                continue
            now = time.monotonic()
            if now - last_sent < send_interval:
                continue
            last_sent = now
            payload = _encode_analysis(analysis, settings.processing.annotated_jpeg_quality)
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    except Exception:
        with contextlib.suppress(Exception):
            await websocket.close()
    finally:
        processor.unsubscribe_frames(sub_id)


def _encode_analysis(analysis, quality: int) -> dict:
    frame = analysis.annotated_frame
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    image_b64 = base64.b64encode(buffer.tobytes()).decode("ascii") if ok else ""
    return {
        "type": "frame",
        "camera_id": analysis.camera_id,
        "frame_id": analysis.frame_id,
        "timestamp": analysis.timestamp,
        "image": image_b64,
        "analysis": {
            "people_count": len(analysis.tracks),
            "detections": analysis.detections.to_dict()["detections"],
            "tracks": [
                {
                    "track_id": t.track_id,
                    "bbox": [round(v, 1) for v in t.bbox],
                    "activity": t.extra.get("activity", "unknown"),
                    "fall_state": t.extra.get("fall_state", "normal"),
                    "confidence": round(t.confidence, 3),
                }
                for t in analysis.tracks
            ],
            "crowd": analysis.crowd.to_dict() if analysis.crowd else None,
            "metrics": analysis.metrics,
        },
    }


@router.websocket("/ws/events")
async def ws_events(websocket: WebSocket) -> None:
    bus = get_bus(websocket.app)
    await websocket.accept()
    loop = asyncio.get_running_loop()
    bridge_queue: asyncio.Queue = asyncio.Queue(maxsize=200)
    subscription = bus.subscribe(AsyncQueueBridge(loop, bridge_queue))

    # Replay a short backlog so clients render history immediately.
    for event in bus.recent(limit=20):
        with contextlib.suppress(Exception):
            await websocket.send_json(event.to_websocket_dict())

    try:
        while True:
            try:
                event = await asyncio.wait_for(bridge_queue.get(), timeout=15.0)
                await websocket.send_json(event.to_websocket_dict())
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "heartbeat", "timestamp": time.time()})
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(subscription)


def _dumps(payload: dict) -> str:
    return json.dumps(payload, default=str)
