"""Model lifecycle management: device resolution, caching, load logging."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.core.exceptions import ModelLoadError
from app.core.logging import get_logger

logger = get_logger("models")


def _resolve_device(requested: str, task: str = "detect") -> str:
    """Resolve 'auto' to the best available device, honoring explicit choices."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _load_ultralytics_model(
    model_ref: str | Path,
    task: str,
    device: str = "auto",
) -> tuple[object, str]:
    """Load an Ultralytics model and resolve the execution device.

    Shared by the detector and the pose estimator so every model in the
    process goes through one code path with consistent logging.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - install-dependent
        raise ModelLoadError(
            "ultralytics is not installed. Install it with: pip install -r requirements.txt"
        ) from exc

    model = YOLO(str(model_ref))
    resolved = _resolve_device(device, task=task)
    return model, resolved


@dataclass
class LoadedModel:
    """A loaded model plus metadata for introspection and metrics."""

    model: object
    task: str
    device: str
    reference: str
    load_ms: float
    loaded_at: float = field(default_factory=time.time)


class ModelManager:
    """Loads and caches Ultralytics models per (reference, task).

    A single manager instance is shared by the detector, tracker and pose
    estimator so a model file is only ever read from disk once per process,
    and every load is logged with its duration and device.
    """

    def __init__(self, device: str = "auto") -> None:
        self._requested_device = device
        self._models: dict[tuple[str, str], LoadedModel] = {}
        self._lock = threading.Lock()

    @property
    def device(self) -> str:
        return self._resolve()

    def _resolve(self) -> str:
        return _resolve_device(self._requested_device)

    def load_model(self, model_ref: str | Path, task: str) -> tuple[object, str]:
        """Return a cached model or load it (thread-safe, logged)."""
        key = (str(model_ref), task)
        with self._lock:
            cached = self._models.get(key)
            if cached is not None:
                return cached.model, cached.device
            logger.info("Loading model %s (task=%s)...", model_ref, task)
            start = time.perf_counter()
            try:
                model, device = _load_ultralytics_model(model_ref, task)
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(f"Failed to load model {model_ref}: {exc}") from exc
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._models[key] = LoadedModel(
                model=model,
                task=task,
                device=device,
                reference=str(model_ref),
                load_ms=elapsed_ms,
            )
            logger.info("Model %s ready on %s in %.0f ms", model_ref, device, elapsed_ms)
            return model, device

    def invalidate(self, model_ref: str | Path | None = None) -> None:
        """Drop cached models (all, or one reference)."""
        with self._lock:
            if model_ref is None:
                self._models.clear()
            else:
                self._models.pop((str(model_ref), "detect"), None)
                self._models.pop((str(model_ref), "pose"), None)

    def stats(self) -> dict:
        with self._lock:
            models = [
                {
                    "reference": m.reference,
                    "task": m.task,
                    "device": m.device,
                    "load_ms": round(m.load_ms, 1),
                }
                for m in self._models.values()
            ]
        return {
            "requested_device": self._requested_device,
            "resolved_device": self.device,
            "loaded_models": models,
        }


_default_manager: ModelManager | None = None
_default_lock = threading.Lock()


def default_manager() -> ModelManager:
    """Process-wide manager (device decided on first use)."""
    global _default_manager
    with _default_lock:
        if _default_manager is None:
            try:
                import torch  # noqa: F401

                _default_manager = ModelManager()
            except ImportError:
                _default_manager = ModelManager()
        return _default_manager


def configure_default_manager(device: str) -> ModelManager:
    """(Re)create the process-wide manager with an explicit device choice."""
    global _default_manager
    with _default_lock:
        _default_manager = ModelManager(device=device)
        return _default_manager
