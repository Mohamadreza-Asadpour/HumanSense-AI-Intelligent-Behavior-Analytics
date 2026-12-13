"""Application configuration: typed, validated, layered.

Layers (later wins):
    1. ``config/default.yaml``
    2. ``config/<environment>.yaml`` (``HUMANSENSE_ENV`` or the ``env`` argument)
    3. Environment variables (``HUMANSENSE_SECTION__KEY=value``, JSON for lists)
    4. Explicit ``overrides`` mapping (used by tests and the API)

All relative paths in the configuration are resolved against the process
working directory; run the application from the repository root (or set
absolute paths).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import ConfigError

ENV_PREFIX = "HUMANSENSE_"
SUPPORTED_SQL_PREFIXES = ("sqlite:///", "postgresql://", "postgresql+psycopg2://")
VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class AppMeta(BaseModel):
    name: str = "HumanSense AI"
    environment: str = "default"


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(default_factory=list)


class DatabaseConfig(BaseModel):
    url: str
    echo: bool = False
    pool_pre_ping: bool = True

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        if not value.startswith(SUPPORTED_SQL_PREFIXES):
            raise ValueError("database.url must start with one of: " + ", ".join(SUPPORTED_SQL_PREFIXES))
        return value


class LoggingConfig(BaseModel):
    level: str = "INFO"
    json_logs: bool = False
    log_dir: str = "logs"
    rotating_file: bool = True
    max_bytes: int = Field(default=5_242_880, gt=0)
    backup_count: int = Field(default=5, ge=0)

    @field_validator("level")
    @classmethod
    def _validate_level(cls, value: str) -> str:
        upper = value.upper()
        if upper not in VALID_LOG_LEVELS:
            raise ValueError(f"logging.level must be one of {sorted(VALID_LOG_LEVELS)}")
        return upper


class DetectionConfig(BaseModel):
    model: str = "yolo11n.pt"
    weights_dir: str = "ml/checkpoints"
    confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    device: str = "auto"
    image_size: int = Field(default=640, gt=0)


class TrackingConfig(BaseModel):
    tracker: str = "bytetrack"
    track_buffer: int = Field(default=30, ge=1)
    match_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    max_history: int = Field(default=300, ge=10)

    @field_validator("tracker")
    @classmethod
    def _validate_tracker(cls, value: str) -> str:
        allowed = {"bytetrack", "iou"}
        if value not in allowed:
            raise ValueError(f"tracking.tracker must be one of {sorted(allowed)}")
        return value


class PoseConfig(BaseModel):
    backend: str = "yolo-pose"
    model: str = "yolo11n-pose.pt"
    weights_dir: str = "ml/checkpoints"
    confidence: float = Field(default=0.30, ge=0.0, le=1.0)
    model_asset_path: str = "ml/checkpoints/pose_landmarker_lite.task"

    @field_validator("backend")
    @classmethod
    def _validate_backend(cls, value: str) -> str:
        allowed = {"yolo-pose", "mediapipe", "none"}
        if value not in allowed:
            raise ValueError(f"pose.backend must be one of {sorted(allowed)}")
        return value


class ActivityConfig(BaseModel):
    classifier: str = "lstm"
    sequence_length: int = Field(default=32, ge=8)
    sequence_stride: int = Field(default=4, ge=1)
    smoothing_window: int = Field(default=5, ge=1)
    unknown_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    lstm_checkpoint: str = "ml/checkpoints/activity_lstm.pt"

    @field_validator("classifier")
    @classmethod
    def _validate_classifier(cls, value: str) -> str:
        allowed = {"rule-based", "lstm"}
        if value not in allowed:
            raise ValueError(f"activity.classifier must be one of {sorted(allowed)}")
        return value


class FallConfig(BaseModel):
    enabled: bool = True
    aspect_ratio_threshold: float = Field(default=1.05, gt=0.0)
    lying_torso_angle_deg: float = Field(default=45.0, gt=0.0, le=90.0)
    hip_drop_ratio: float = Field(default=0.18, gt=0.0, le=1.0)
    vertical_speed_threshold: float = Field(default=0.35, gt=0.0)  # frame-heights/second
    confirm_window: int = Field(default=8, ge=1)
    cooldown_seconds: float = Field(default=12.0, ge=0.0)
    min_confidence: float = Field(default=0.55, ge=0.0, le=1.0)


class AnomalyConfig(BaseModel):
    enabled: bool = True
    speed_window: int = Field(default=30, ge=5)
    speed_z_threshold: float = Field(default=3.0, gt=1.0)
    sudden_acceleration_ratio: float = Field(default=2.5, gt=1.0)
    direction_change_angle_deg: float = Field(default=120.0, gt=0.0, le=180.0)
    inactivity_seconds: float = Field(default=30.0, gt=0.0)
    min_track_age_frames: int = Field(default=20, ge=1)
    cooldown_seconds: float = Field(default=45.0, ge=0.0)


class ZoneConfig(BaseModel):
    id: str
    name: str = ""
    polygon: list[list[float]]
    thresholds: dict[str, int] = Field(default_factory=dict)
    capacity: int | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("zone id must not be empty")
        return value

    @field_validator("polygon")
    @classmethod
    def _validate_polygon(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) < 3:
            raise ValueError("zone polygon needs at least 3 points")
        for point in value:
            if len(point) != 2:
                raise ValueError("each zone polygon point must be [x, y]")
        return value


class CrowdConfig(BaseModel):
    density_levels: dict[str, int]
    zones: list[ZoneConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_levels(self) -> CrowdConfig:
        levels = self.density_levels
        for key in ("low", "medium", "high"):
            if key not in levels:
                raise ValueError(f"crowd.density_levels must define '{key}'")
        if not (levels["low"] <= levels["medium"] <= levels["high"]):
            raise ValueError("crowd.density_levels thresholds must be non-decreasing")
        return self


class ProcessingConfig(BaseModel):
    target_fps: float = Field(default=10.0, gt=0.0)
    max_frame_width: int = Field(default=960, ge=0)
    frame_queue_size: int = Field(default=4, ge=1)
    drop_frames_on_overload: bool = True
    save_snapshots: bool = True
    snapshot_event_types: list[str] = Field(default_factory=lambda: ["fall_confirmed", "fall_suspected"])
    snapshot_dir: str = "snapshots"
    annotated_jpeg_quality: int = Field(default=70, ge=1, le=100)
    live_frame_interval_ms: int = Field(default=400, ge=50)


class EventsConfig(BaseModel):
    default_cooldown_seconds: float = Field(default=10.0, ge=0.0)
    cooldowns: dict[str, float] = Field(default_factory=dict)
    in_memory_buffer: int = Field(default=500, ge=10)


class StorageConfig(BaseModel):
    data_dir: str = "data"
    uploads_dir: str = "data/uploads"
    max_upload_mb: int = Field(default=200, gt=0)
    allowed_upload_extensions: list[str] = Field(
        default_factory=lambda: [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    )
    snapshot_retention_hours: int = Field(default=72, ge=0)


class AppConfig(BaseSettings):
    """Full, validated application configuration.

    Environment variables with the ``HUMANSENSE_`` prefix override file
    values, e.g. ``HUMANSENSE_DATABASE__URL`` or
    ``HUMANSENSE_DETECTION__CONFIDENCE``.
    """

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter="__",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: Any,
        env_settings: Any,
        dotenv_settings: Any,
        file_secret_settings: Any,
    ) -> tuple[Any, ...]:
        # Priority: environment variables > .env file > YAML kwargs > defaults.
        return (env_settings, dotenv_settings, init_settings, file_secret_settings)

    app: AppMeta = Field(default_factory=AppMeta)
    server: ServerConfig = Field(default_factory=ServerConfig)
    database: DatabaseConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    pose: PoseConfig = Field(default_factory=PoseConfig)
    activity: ActivityConfig = Field(default_factory=ActivityConfig)
    fall: FallConfig = Field(default_factory=FallConfig)
    anomaly: AnomalyConfig = Field(default_factory=AnomalyConfig)
    crowd: CrowdConfig
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (returns a new dict)."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value) if isinstance(value, (dict, list)) else value
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration file {path} must contain a mapping at top level")
    return data


def load_settings(
    env: str | None = None,
    config_dir: str | Path = "config",
    overrides: Mapping[str, Any] | None = None,
) -> AppConfig:
    """Load, merge and validate configuration.

    Raises :class:`ConfigError` with a summary of *all* validation problems.
    """
    config_dir = Path(config_dir)
    environment = env or os.getenv(f"{ENV_PREFIX}ENV", "development")

    merged = _read_yaml(config_dir / "default.yaml")
    env_file = config_dir / f"{environment}.yaml"
    if env_file.exists():
        merged = _deep_merge(merged, _read_yaml(env_file))
    if overrides:
        merged = _deep_merge(merged, overrides)

    try:
        return AppConfig(**merged)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed: {exc}") from exc


def ensure_runtime_dirs(settings: AppConfig) -> None:
    """Create directories the application writes to (idempotent)."""
    for directory in (
        Path(settings.logging.log_dir),
        Path(settings.storage.data_dir),
        Path(settings.storage.uploads_dir),
        Path(settings.processing.snapshot_dir),
        Path(settings.detection.weights_dir),
    ):
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # pragma: no cover - filesystem-dependent
            raise ConfigError(f"Cannot create required directory {directory}: {exc}") from exc


def resolve_model_path(weights_dir: str, model_file: str | None = None) -> Path:
    """Resolve a model filename inside a weights directory."""
    return Path(weights_dir) / (model_file or "")
