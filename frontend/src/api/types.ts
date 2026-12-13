/**
 * TypeScript interfaces for the HumanSense AI backend API contract
 * (FastAPI at :8000, all JSON). Only shapes documented in the contract
 * are declared; unstructured dicts use `MetadataDict` / `JsonValue`.
 */

export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

/** Unstructured metadata / config dicts returned by the backend. */
export type MetadataDict = Record<string, unknown>;

export interface ApiErrorBody {
  code: string | number;
  message: string;
  details: Record<string, unknown> | null;
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

export interface HealthStatus {
  status: string;
  version: string;
  environment: string;
}

export interface SystemStatus {
  status: string;
  version: string;
  environment: string;
  database: string;
  cameras_running: number;
  cameras_total: number;
  uptime_seconds: number;
}

export interface ModelInfo {
  reference: string;
  task: string;
  device: string;
  load_ms: number;
}

export interface DetectionLatency {
  detection: number;
  pose: number;
  activity: number;
  total: number;
}

/** Unspecified inner shape (contract: `stream_health: {...}`). */
export interface StreamHealth {
  [key: string]: JsonValue;
}

export interface CameraMetrics {
  camera_id: string;
  running: boolean;
  state: string;
  fps: number;
  frames_processed: number;
  frames_captured: number;
  frames_dropped: number;
  people_count: number;
  latency_ms: number;
  stream_health: StreamHealth;
  error: string | null;
}

export interface ModelsBlock {
  requested_device: string;
  resolved_device: string;
  loaded_models: ModelInfo[];
}

export interface SystemMetrics {
  processing_fps: number;
  people_count: number;
  frames_processed: number;
  frames_dropped: number;
  latency_ms: DetectionLatency;
  models: ModelsBlock;
  cameras: CameraMetrics[];
}

// ---------------------------------------------------------------------------
// Cameras
// ---------------------------------------------------------------------------

export interface Camera {
  id: string;
  name: string;
  source: string;
  source_type: string;
  enabled: boolean;
  target_fps: number;
  created_at: string;
  running: boolean;
  status: string;
}

export interface CameraListResponse {
  cameras: Camera[];
  total: number;
}

export interface CameraCreatePayload {
  id?: string;
  name?: string;
  source: string;
  target_fps?: number;
  enabled?: boolean;
}

export interface CameraUpdatePayload {
  name?: string;
  enabled?: boolean;
  target_fps?: number;
  config?: MetadataDict;
}

export interface CameraActionResponse {
  ok: boolean;
  camera_id: string;
  action: string;
  message: string;
}

// ---------------------------------------------------------------------------
// Videos
// ---------------------------------------------------------------------------

export type VideoStatus = 'uploaded' | 'processing' | 'processed' | 'failed';

export interface VideoItem {
  id: string;
  original_name: string;
  size_bytes: number;
  width: number;
  height: number;
  fps: number;
  duration_seconds: number;
  status: VideoStatus;
  error: string | null;
  created_at: string;
}

export interface VideoListResponse {
  videos: VideoItem[];
  total: number;
}

// ---------------------------------------------------------------------------
// Detection configuration
// ---------------------------------------------------------------------------

export interface DetectionStatus {
  model: string;
  device: string;
  confidence: number;
  iou_threshold: number;
  image_size: number[] | { width: number; height: number };
  tracker: string;
  pose_backend: string;
  activity_classifier: string;
  activity_classifier_source: string;
  loaded_models: ModelInfo[];
}

export interface DetectionConfigPayload {
  confidence?: number;
  iou_threshold?: number;
}

export interface DetectionConfigResponse {
  confidence: number;
  iou_threshold: number;
  applies_to: string;
}

// ---------------------------------------------------------------------------
// Analytics
// ---------------------------------------------------------------------------

export interface AnalyticsOverview {
  cameras_total: number;
  cameras_running: number;
  people_count: number;
  crowd_level: string;
  fall_events_24h: number;
  active_events_1h: number;
  processing_fps: number;
  system_healthy: boolean;
  classifier_source: string;
}

export interface ActivityRecord {
  camera_id: string;
  track_id: number | string | null;
  activity: string;
  confidence: number;
  classifier: string;
  started_at: string;
  ended_at: string | null;
}

export interface ActivitiesResponse {
  distribution: Record<string, number>;
  recent: ActivityRecord[];
  classifier: string;
}

export interface CrowdZone {
  zone_id: string;
  name: string;
  person_count: number;
  density_level: string;
  capacity: number | null;
}

export interface CrowdCurrent {
  camera_id: string;
  total_count: number;
  overall_level: string;
  zones: CrowdZone[];
}

export interface CrowdHistoryPoint {
  camera_id: string;
  timestamp: string;
  total_count: number;
  overall_level: string;
  zones: CrowdZone[];
}

export interface CrowdThresholds {
  low: number;
  medium: number;
  high: number;
}

export interface CrowdResponse {
  current: CrowdCurrent | null;
  history: CrowdHistoryPoint[];
  thresholds: CrowdThresholds;
  note: string;
}

/** Unspecified inner shape (contract: `movement: {...}`). */
export interface MovementDetail {
  [key: string]: JsonValue;
}

export interface MovementTrack {
  track_id: number | string;
  activity: string;
  movement: MovementDetail;
}

export interface MovementCamera {
  camera_id: string;
  tracks: MovementTrack[];
}

export interface MovementResponse {
  cameras: MovementCamera[];
  note: string;
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

export interface EventItem {
  event_id: string;
  event_type: string;
  camera_id: string;
  track_id: number | string | null;
  timestamp: string;
  confidence: number;
  severity: string;
  message: string;
  metadata: MetadataDict;
  snapshot_path: string | null;
}

export interface EventListResponse {
  events: EventItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface EventStatistics {
  window_hours: number;
  total_events: number;
  fall_events: number;
  by_type: Record<string, number>;
  by_severity: Record<string, number>;
}

// ---------------------------------------------------------------------------
// WebSocket messages
// ---------------------------------------------------------------------------

export interface WsHeartbeatMessage {
  type: 'heartbeat';
  timestamp?: string;
}

export interface WsConnectedMessage {
  type: 'connected';
  [key: string]: JsonValue | undefined;
}

export interface WsErrorMessage {
  type: 'error';
  message?: string;
  [key: string]: JsonValue | undefined;
}

export interface LiveTrack {
  track_id: number | string;
  bbox: number[];
  activity: string;
  fall_state: string | null;
  confidence: number;
}

export interface LiveAnalysis {
  people_count: number;
  detections: unknown[];
  tracks: LiveTrack[];
  crowd: MetadataDict | null;
  metrics: MetadataDict | null;
}

export interface LiveFrameMessage {
  type: 'frame';
  camera_id: string;
  frame_id: number | string;
  timestamp: string;
  image: string;
  analysis: LiveAnalysis;
}

export type LiveStreamMessage =
  | LiveFrameMessage
  | WsConnectedMessage
  | WsHeartbeatMessage
  | WsErrorMessage;
