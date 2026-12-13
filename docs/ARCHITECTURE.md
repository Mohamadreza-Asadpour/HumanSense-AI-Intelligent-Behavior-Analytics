# Architecture

## Module map

| Package | Responsibility |
|---|---|
| `app.processing.video_source` | VideoSource interface; webcam/file/RTSP implementations; AsyncVideoSource (threaded buffering, reconnection, health, drop accounting) |
| `app.detection` | Detector interface, YOLO wrapper, mock/scripted detectors for tests, ModelManager (device resolution, model cache) |
| `app.tracking` | BYTETrack (Ultralytics) + IoU/Hungarian fallback; TrackManager (persistent state, trajectory, expiry) |
| `app.pose` | COCO-17 landmark schema; geometry utilities; YOLO-pose + MediaPipe backends |
| `app.activity` | 24-dim feature contract; SequenceBuilder; rule-based + LSTM classifiers |
| `app.behavior` | FallDetector state machine; AnomalyDetector framework (neutral labels); BehaviorAnalyzer facade |
| `app.crowd` | ZoneManager (polygons); CrowdDensityAnalyzer (levels, history, thresholds) |
| `app.analytics` | MovementAnalyzer (per-second kinematics); aggregates |
| `app.events` | Event models; thread-safe EventBus; EventEngine (cooldown dedup, severity, snapshots) |
| `app.database` | SQLAlchemy models; Database; repositories |
| `app.api` | Typed routes + schemas; WS live/events |
| `app.processing.pipeline` | FramePipeline — wires everything per frame; VideoProcessor — per-camera worker thread; ProcessingManager — registry/lifecycle |

## Threading model

* One **reader thread** per camera (`AsyncVideoSource`) — live sources keep
  a freshest-frame slot (drops counted); file sources use backpressure so
  no frame is lost.
* One **worker thread** per camera (`VideoProcessor`) — runs the pipeline at
  `processing.target_fps` (live) or as fast as possible (files), publishes
  `FrameAnalysis` snapshots and annotated frames to subscribers.
* The **API process** never runs inference: handlers read the latest
  snapshot or subscribe to frame queues.
* WS bridges push events/frames from worker threads into asyncio queues via
  `loop.call_soon_threadsafe`.

## Data flow per frame

detection → tracking → pose → per-track (features → activity window;
movement stats; fall FSM; anomaly detectors) → crowd snapshot → zone
transitions → event engine (cooldown dedup → severity → snapshot hook →
bus + persistence) → annotated frame → live subscribers.

## Key design decisions

* **Single feature contract** (`FEATURE_NAMES`, 24 dims) shared by the rule
  baseline, the LSTM, training and serving — no train/serve skew.
* **All temporal features per second** (timestamp-based), so processing-fps
  drift does not distort behavior signals.
* **Evidence, not vibes**: fall confirmation requires persistence +
  dynamics; episode evidence survives tracker id switches; static lying is
  never confirmed.
* **Neutral anomaly labels** enforced by the event schema.
* **Everything injectable**: detectors, trackers, pose backends,
  classifiers accept test doubles (see tests/integration).
