"""Custom exception hierarchy for HumanSense AI.

Every module raises domain-specific exceptions derived from
:class:`HumanSenseError` so callers can handle failures precisely and the API
layer can map them to HTTP responses in one place.
"""

from __future__ import annotations

from typing import Any


class HumanSenseError(Exception):
    """Base class for all HumanSense AI errors."""

    #: Suggested HTTP status code when surfaced through the API.
    status_code = 500
    #: Short machine-readable error code.
    code = "internal_error"

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class ConfigError(HumanSenseError):
    """Configuration failed validation or could not be loaded."""

    status_code = 500
    code = "config_error"


class VideoSourceError(HumanSenseError):
    """A video source could not be opened or read."""

    status_code = 502
    code = "video_source_error"


class StreamConnectionError(VideoSourceError):
    """A network stream (RTSP/HTTP) failed to connect or timed out."""

    status_code = 502
    code = "stream_connection_error"


class ModelLoadError(HumanSenseError):
    """A model could not be loaded (missing weights, bad backend...)."""

    status_code = 503
    code = "model_load_error"


class InferenceError(HumanSenseError):
    """A model failed during inference."""

    status_code = 500
    code = "inference_error"


class CameraNotFoundError(HumanSenseError):
    status_code = 404
    code = "camera_not_found"


class VideoNotFoundError(HumanSenseError):
    status_code = 404
    code = "video_not_found"


class EventNotFoundError(HumanSenseError):
    status_code = 404
    code = "event_not_found"


class UploadError(HumanSenseError):
    """An uploaded file failed validation."""

    status_code = 400
    code = "upload_error"


class UploadTooLargeError(UploadError):
    status_code = 413
    code = "upload_too_large"


class DatabaseError(HumanSenseError):
    status_code = 500
    code = "database_error"


class PipelineError(HumanSenseError):
    """An internal processing pipeline failure."""

    status_code = 500
    code = "pipeline_error"


class StateError(HumanSenseError):
    """An operation was requested in an invalid state (e.g. starting a
    camera that is already running)."""

    status_code = 409
    code = "state_error"
