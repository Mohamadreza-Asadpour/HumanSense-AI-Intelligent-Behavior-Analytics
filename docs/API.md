# API reference (summary)

Interactive OpenAPI/Swagger at `/docs` when the server runs. Versioned
under `/api/v1`. Errors: `{"code", "message", "details"}` with precise HTTP
status codes (404 unknown id, 409 state conflict, 413 upload too large,
422 validation, 400 upload invalid, 502 stream failure).

## System
- `GET /health` — liveness (no DB)
- `GET /api/v1/system/status` — env, DB, camera counts, uptime
- `GET /api/v1/system/metrics` — fps, people, frames, latency EMA, loaded models

## Cameras
- `GET/POST /api/v1/cameras` — list / create (`{id?, name?, source, target_fps?, enabled?}`)
- `GET/PATCH/DELETE /api/v1/cameras/{id}`
- `POST /api/v1/cameras/{id}/start` · `POST /api/v1/cameras/{id}/stop`

## Videos
- `POST /api/v1/videos/upload` — multipart `file`; extension allowlist, size cap, magic-byte sniff
- `GET /api/v1/videos` · `GET /api/v1/videos/{id}` · `DELETE /api/v1/videos/{id}`
- `POST /api/v1/videos/{id}/process` — run the full pipeline on the file

## Detection
- `GET /api/v1/detection/status` — model, device, thresholds, tracker, pose backend, classifier source
- `POST /api/v1/detection/config` — `{confidence?, iou_threshold?}` (applies to newly started cameras)

## Analytics
- `GET /api/v1/analytics/overview|activities|crowd|movement|falls`

## Events
- `GET /api/v1/events?camera_id=&event_type=&severity=&limit=&offset=`
- `GET /api/v1/events/{id}` · `GET /api/v1/events/statistics?hours=24`

## WebSockets
- `WS /ws/live?camera=<id>` — JSON frames `{type:"frame", image:<b64 jpeg>, analysis:{...}}`, heartbeats; error frame + close 4404 when the camera is not running.
- `WS /ws/events` — backlog (≤20) then live events, heartbeats.

Example event:
```json
{"event_id": "…", "event_type": "fall_confirmed", "camera_id": "cam_1",
 "track_id": 4, "timestamp": "2026-12-13T08:04:32+00:00", "confidence": 0.87,
 "severity": "critical", "message": "Fall confirmed for track 4 (temporal evidence)",
 "metadata": {"signals": {"drop_speed": 1.2, "hip_dropped": 0.31}},
 "snapshot_path": "snapshots/cam_1_fall_confirmed_1734.jpg"}
```
