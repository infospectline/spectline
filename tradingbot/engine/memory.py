"""Identity-isolated, version-aware artifact storage for the Spectline AI engine."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import gzip
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn

try:
    from client import (
        ClientIdentity,
        get_model_dir,
        get_model_path,
        get_results_dir,
        get_runtime_dir,
        resolve_identity,
    )
except ImportError:
    @dataclass(frozen=True)
    class ClientIdentity:
        user_id: str
        market: str
        strategy_id: str
        tradingbot_id: str

        def as_dict(self) -> Dict[str, str]:
            return {
                "user_id": self.user_id,
                "market": self.market,
                "strategy_id": self.strategy_id,
                "tradingbot_id": self.tradingbot_id,
            }

    def resolve_identity(
        market: str,
        user_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
        tradingbot_id: Optional[str] = None,
    ) -> ClientIdentity:
        values = {
            "user_id": user_id,
            "market": market,
            "strategy_id": strategy_id,
            "tradingbot_id": tradingbot_id,
        }
        missing = [key for key, value in values.items() if value is None or not str(value).strip()]
        if missing:
            raise RuntimeError(
                "The project client.py identity resolver is required for incomplete identity: "
                + ", ".join(missing)
            )
        return ClientIdentity(
            user_id=str(user_id).strip(),
            market=str(market).strip().upper().replace("/", "_").replace("\\", "_"),
            strategy_id=str(strategy_id).strip(),
            tradingbot_id=str(tradingbot_id).strip(),
        )

    def _fallback_identity_root(identity: ClientIdentity) -> Path:
        root = Path(os.environ.get("SPECTLINE_DATA_ROOT", Path.cwd() / "DATA"))
        safe = [identity.user_id, identity.market, identity.strategy_id, identity.tradingbot_id]
        return root.joinpath(*[_safe_path_component(item) for item in safe])

    def get_model_dir(identity: ClientIdentity) -> Path:
        return _fallback_identity_root(identity) / "MODELS"

    def get_model_path(identity: ClientIdentity) -> Path:
        return get_model_dir(identity) / "model.pt"

    def get_results_dir(identity: ClientIdentity) -> Path:
        return _fallback_identity_root(identity) / "RESULTS"

    def get_runtime_dir(identity: ClientIdentity) -> Path:
        return get_model_dir(identity) / "RUNTIME"

try:
    from engine.settings import (
        ACTION_CLASSES,
        ACTION_TO_INDEX,
        DEFAULT_ACTION_CONFIDENCE_THRESHOLD,
        LOOKBACK_BY_TIMEFRAME,
        MODEL_FILENAME,
        MODEL_FORMAT_VERSION,
        MODEL_INPUT_TIMEFRAME_ORDER,
        MODEL_OUTPUT_HEADS,
        MODEL_TARGET_SCHEMA,
        OUTCOME_TARGET_NAME,
        PRICE_PARAMETERIZATION,
        PRICE_TARGET_FIELDS,
        PRICE_TARGET_UNITS,
        SUPPORTED_TIMEFRAMES,
    )
except ImportError:
    try:
        from .settings import (
            ACTION_CLASSES,
            ACTION_TO_INDEX,
            DEFAULT_ACTION_CONFIDENCE_THRESHOLD,
            LOOKBACK_BY_TIMEFRAME,
            MODEL_FILENAME,
            MODEL_FORMAT_VERSION,
            MODEL_INPUT_TIMEFRAME_ORDER,
            MODEL_OUTPUT_HEADS,
            MODEL_TARGET_SCHEMA,
            OUTCOME_TARGET_NAME,
            PRICE_PARAMETERIZATION,
            PRICE_TARGET_FIELDS,
            PRICE_TARGET_UNITS,
            SUPPORTED_TIMEFRAMES,
        )
    except ImportError:
        LOOKBACK_BY_TIMEFRAME = {
            "M1": 32,
            "M5": 32,
            "M15": 32,
            "M30": 24,
            "H1": 24,
            "H4": 20,
            "D1": 16,
            "W1": 12,
        }
        SUPPORTED_TIMEFRAMES = tuple(LOOKBACK_BY_TIMEFRAME)
        MODEL_INPUT_TIMEFRAME_ORDER = SUPPORTED_TIMEFRAMES
        MODEL_FILENAME = "model.pth"
        MODEL_FORMAT_VERSION = 5
        MODEL_TARGET_SCHEMA = "AUTONOMOUS_ACTION_ENTRY_SL_TP_V1"
        ACTION_CLASSES = ("WAIT", "BUY", "SELL")
        ACTION_TO_INDEX = {name: index for index, name in enumerate(ACTION_CLASSES)}
        PRICE_TARGET_FIELDS = ("entry", "stop_loss", "take_profit")
        PRICE_TARGET_UNITS = "ATR_OFFSETS_FROM_LAST_CLOSED_CLOSE"
        PRICE_PARAMETERIZATION = "ENTRY_OFFSET_AND_POSITIVE_SL_TP_DISTANCES_ATR"
        OUTCOME_TARGET_NAME = "TP_BEFORE_SL_AUXILIARY"
        MODEL_OUTPUT_HEADS = ("action_head", "price_head", "outcome_head")
        DEFAULT_ACTION_CONFIDENCE_THRESHOLD = 0.50


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

STORAGE_SCHEMA_VERSION = 2
SOURCE_FINGERPRINT_SCHEMA_VERSION = 1
MODEL_CHECKPOINT_SCHEMA_VERSION = 2
INFERENCE_METADATA_VERSION = 2
BUNDLE_STORAGE_DIRECTORY = Path("AI_PREPARATION") / "TRAINING_BUNDLES"
DATASET_STORAGE_DIRECTORY = Path("AI_PREPARATION") / "DATASETS"
SCALER_STORAGE_DIRECTORY = Path("AI_PREPARATION") / "SCALERS"
DEFAULT_BUNDLE_SUFFIX = ".json.gz"
DEFAULT_DATASET_SUFFIX = ".dataset.json.gz"
_SAFE_COMPONENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")
_THREAD_LOCKS: Dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


# ============================================================================
# ERRORS AND DATA TYPES
# ============================================================================

class MemoryErrorBase(RuntimeError):
    """Base exception for Spectline memory operations."""


class MemoryValidationError(MemoryErrorBase, ValueError):
    """Raised when stored data or an artifact violates its storage contract."""


class MemoryIntegrityError(MemoryErrorBase):
    """Raised when an artifact no longer matches its stored checksum."""


class MemoryVersionError(MemoryErrorBase):
    """Raised when an immutable artifact version cannot be registered or loaded."""


@dataclass
class FeatureScaler:
    """Backward-compatible standard scaler used by the original model interface."""

    mean: np.ndarray
    std: np.ndarray

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float32).reshape(-1)
        self.std = np.asarray(self.std, dtype=np.float32).reshape(-1)
        if self.mean.size == 0 or self.std.size == 0:
            raise ValueError("Scaler mean and standard deviation cannot be empty.")
        if self.mean.shape != self.std.shape:
            raise ValueError("Scaler mean and standard deviation must have equal shapes.")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.std)):
            raise ValueError("Scaler values must be finite.")
        self.std = np.where(self.std < 1e-6, 1.0, self.std).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "method": "standard_legacy",
        }


class _PhaseAStorageProgress:
    """Coordinate Phase A progress across source checks, data preparation and storage."""

    def __init__(
        self,
        callback: Optional[Callable[[int, str, str], None]],
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("progress_callback must be callable.")
        self.callback = callback
        self.last_progress = -1
        self.current_stage = "A0/8 START"
        self.started_at = time.perf_counter()

    def update(self, progress: float, stage: str, message: str) -> None:
        """Emit monotonic Phase A progress in the agreed 0-20 percent range."""
        self.current_stage = str(stage)
        value = max(0, min(20, int(round(float(progress)))))
        if value <= self.last_progress:
            return
        self.last_progress = value
        if self.callback is None:
            return
        try:
            self.callback(value, f"Phase A | {self.current_stage}", str(message))
        except Exception as error:
            print(
                f"[TRAIN][WARNING] Phase A progress callback failed: {error}",
                flush=True,
            )

    def forward_preparation_progress(
        self,
        progress: Any,
        stage: str,
        message: str,
    ) -> None:
        """Map engine.data progress into the preparation portion of Phase A."""
        try:
            source_value = max(0.0, min(20.0, float(progress)))
        except (TypeError, ValueError):
            source_value = 0.0
        # Reserve the final part of Phase A for source re-checking and persistence.
        mapped_value = 3.0 + (source_value / 20.0) * 13.0
        normalized_stage = str(stage or "A1-A8 DATA PREPARATION")
        prefix = "Phase A | "
        if normalized_stage.startswith(prefix):
            normalized_stage = normalized_stage[len(prefix):]
        self.update(mapped_value, normalized_stage, message)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.perf_counter() - self.started_at)


def _training_bundle_is_valid(bundle: Mapping[str, Any]) -> bool:
    """Return whether a prepared bundle passed its own structural validation."""
    validation = bundle.get("validation")
    if not isinstance(validation, Mapping) or validation.get("valid") is not True:
        return False
    return str(bundle.get("status", "")).strip().upper() != "INVALID"


def _find_reusable_training_data_bundle(
    resolved: ClientIdentity,
    current_snapshot: Mapping[str, Any],
) -> Optional[Tuple[Dict[str, Any], Path]]:
    """Find the newest intact and validated bundle matching the source snapshot."""
    bundle_directory = _bundle_directory(resolved)
    if not bundle_directory.is_dir():
        return None

    try:
        candidates = sorted(
            bundle_directory.glob(f"*{DEFAULT_BUNDLE_SUFFIX}"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
    except OSError as error:
        raise MemoryValidationError(
            f"Could not inspect Training Data Bundle directory: {error}"
        ) from error

    # Only inspect the newest bundle. A stale or corrupt newest bundle triggers a rebuild.
    if not candidates:
        return None

    candidate_path = candidates[0]
    candidate_id = candidate_path.name[: -len(DEFAULT_BUNDLE_SUFFIX)]
    try:
        bundle, envelope, loaded_path = _load_training_data_bundle_record(
            candidate_id,
            identity=resolved,
        )
    except PermissionError:
        raise
    except (FileNotFoundError, MemoryIntegrityError, MemoryValidationError, OSError, ValueError):
        return None

    if not _training_bundle_is_valid(bundle):
        return None
    if envelope.get("source_fingerprint_schema_version") != SOURCE_FINGERPRINT_SCHEMA_VERSION:
        return None

    stored_manifest = envelope.get("source_manifest")
    if not isinstance(stored_manifest, Mapping):
        return None
    stored_fingerprint = hashlib.sha256(
        _canonical_json(dict(stored_manifest)).encode("utf-8")
    ).hexdigest()
    if stored_fingerprint != envelope.get("source_fingerprint"):
        return None
    if stored_fingerprint != current_snapshot.get("fingerprint"):
        return None
    if _canonical_json(dict(stored_manifest)) != _canonical_json(current_snapshot.get("manifest", {})):
        return None

    return bundle, loaded_path


def _function_accepts_keyword(function: Callable[..., Any], keyword: str) -> bool:
    """Check whether a callable accepts a keyword or arbitrary keyword arguments."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == keyword or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _validate_prepared_training_bundle(bundle: Any) -> Dict[str, Any]:
    """Reject incomplete or invalid payloads before they become reusable artifacts."""
    if not isinstance(bundle, Mapping):
        raise MemoryValidationError("Training data preparation returned an invalid bundle.")
    normalized = dict(bundle)
    validation = normalized.get("validation")
    if not isinstance(validation, Mapping):
        raise MemoryValidationError("Training Data Bundle is missing its validation report.")
    if validation.get("valid") is not True or str(normalized.get("status", "")).upper() == "INVALID":
        errors = validation.get("errors", [])
        if isinstance(errors, Sequence) and not isinstance(errors, (str, bytes)):
            detail = "; ".join(str(item) for item in errors[:3])
        else:
            detail = str(errors or "No validation details were provided.")
        raise MemoryValidationError(
            "Training Data Bundle validation failed" + (f": {detail}" if detail else ".")
        )
    return normalized


# ============================================================================
# IDENTITY AND PATH HELPERS
# ============================================================================

def _safe_path_component(value: Any) -> str:
    normalized = str(value).strip()
    if not _SAFE_COMPONENT_PATTERN.fullmatch(normalized) or normalized in {".", ".."}:
        raise MemoryValidationError("Identity contains an invalid path component.")
    return normalized


def _identity_dict(identity: Any) -> Dict[str, str]:
    if isinstance(identity, Mapping):
        raw = dict(identity)
    else:
        method = getattr(identity, "as_dict", None)
        if not callable(method):
            raise TypeError("identity must provide as_dict() or be a mapping.")
        raw = method()
    required = ("user_id", "market", "strategy_id", "tradingbot_id")
    missing = [key for key in required if raw.get(key) is None or not str(raw[key]).strip()]
    if missing:
        raise MemoryValidationError("Identity is incomplete: " + ", ".join(missing))
    return {
        "user_id": _safe_path_component(raw["user_id"]),
        "market": _safe_path_component(str(raw["market"]).upper().replace("/", "_").replace("\\", "_")),
        "strategy_id": _safe_path_component(raw["strategy_id"]),
        "tradingbot_id": _safe_path_component(raw["tradingbot_id"]),
    }


def _resolve_memory_identity(
    market: str,
    identity: Optional[ClientIdentity] = None,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> ClientIdentity:
    normalized_market = str(market).strip().upper().replace("/", "_").replace("\\", "_")
    if not normalized_market:
        raise MemoryValidationError("market cannot be empty.")
    if identity is not None:
        identity_values = _identity_dict(identity)
        if identity_values["market"] != normalized_market:
            raise MemoryValidationError(
                f"Identity market {identity_values['market']} does not match {normalized_market}."
            )
        if isinstance(identity, ClientIdentity):
            return identity
        return resolve_identity(
            market=identity_values["market"],
            user_id=identity_values["user_id"],
            strategy_id=identity_values["strategy_id"],
            tradingbot_id=identity_values["tradingbot_id"],
        )
    return resolve_identity(
        market=normalized_market,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )


def _resolve_identity_from_bundle(
    bundle: Mapping[str, Any],
    identity: Optional[ClientIdentity] = None,
) -> ClientIdentity:
    stored_identity = bundle.get("identity")
    if identity is not None:
        if _identity_dict(stored_identity) != _identity_dict(identity):
            raise PermissionError("Training data identity does not match the requested TradingBot.")
        return identity
    values = _identity_dict(stored_identity)
    return resolve_identity(
        market=values["market"],
        user_id=values["user_id"],
        strategy_id=values["strategy_id"],
        tradingbot_id=values["tradingbot_id"],
    )


def model_dir(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
) -> Path:
    resolved = _resolve_memory_identity(
        market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    return Path(get_model_dir(resolved)).expanduser().resolve()


def _legacy_model_path(identity: ClientIdentity) -> Path:
    return Path(get_model_path(identity)).expanduser().resolve()


def _version_registry() -> Any:
    module_candidates = []
    if __package__:
        module_candidates.append(f"{__package__}.versions")
    module_candidates.append("engine.versions")
    last_error: Optional[BaseException] = None
    for module_name in module_candidates:
        try:
            module = importlib.import_module(module_name)
            getter = getattr(module, "get_default_registry", None)
            if callable(getter):
                return getter()
        except (ImportError, ModuleNotFoundError) as error:
            last_error = error
    raise MemoryVersionError("engine.versions.VersionRegistry is unavailable.") from last_error


def model_path(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
    version_id: Optional[str] = None,
    approved_only: bool = True,
) -> Path:
    resolved = _resolve_memory_identity(
        market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    registry = _version_registry()
    if version_id is not None:
        record = registry.get_version("model", version_id, identity=resolved)
        if approved_only and record.status != "APPROVED":
            raise MemoryVersionError("Requested model version is not approved.")
        registry.verify_artifact("model", version_id, identity=resolved)
        return Path(record.artifact_uri).resolve()
    approved = registry.latest_approved("model", identity=resolved)
    if approved is not None:
        registry.verify_artifact("model", approved.version_id, identity=resolved)
        return Path(approved.artifact_uri).resolve()
    return _legacy_model_path(resolved)


def _bundle_directory(identity: ClientIdentity) -> Path:
    return (
        Path(get_runtime_dir(identity)).expanduser().resolve()
        / BUNDLE_STORAGE_DIRECTORY
    )


def _dataset_directory(identity: ClientIdentity) -> Path:
    return (
        Path(get_runtime_dir(identity)).expanduser().resolve()
        / DATASET_STORAGE_DIRECTORY
    )

def _validate_bundle_id(bundle_id: str) -> str:
    value = str(bundle_id).strip()
    if value.endswith(DEFAULT_BUNDLE_SUFFIX):
        value = value[: -len(DEFAULT_BUNDLE_SUFFIX)]
    if not _SAFE_COMPONENT_PATTERN.fullmatch(value) or value in {".", ".."}:
        raise MemoryValidationError("Invalid artifact identifier.")
    return value


def training_bundle_path(identity: ClientIdentity, bundle_id: str) -> Path:
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    safe_id = _validate_bundle_id(bundle_id)
    return _bundle_directory(identity) / f"{safe_id}{DEFAULT_BUNDLE_SUFFIX}"


def _thread_lock(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


def _atomic_write_bytes(path: Path, payload: bytes, *, immutable: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None
    with _thread_lock(path):
        if immutable and path.exists():
            raise FileExistsError(f"Immutable artifact already exists: {path}")
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=path.parent,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(payload)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            try:
                os.chmod(temporary_path, 0o600)
            except OSError:
                pass
            if immutable:
                try:
                    os.link(temporary_path, path)
                except FileExistsError:
                    raise
                except OSError:
                    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    try:
                        with os.fdopen(descriptor, "wb") as destination:
                            destination.write(payload)
                            destination.flush()
                            os.fsync(destination.fileno())
                    except Exception:
                        try:
                            path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        raise
            else:
                os.replace(temporary_path, path)
                temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass


def _atomic_write_gzip_json(path: Path, payload: Mapping[str, Any], *, immutable: bool) -> None:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    buffer_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with gzip.open(buffer_path, "wb", compresslevel=6) as compressed_file:
            compressed_file.write(encoded)
       
        with buffer_path.open("rb+") as file_handle:
            os.fsync(file_handle.fileno())

        payload_bytes = buffer_path.read_bytes()
        _atomic_write_bytes(path, payload_bytes, immutable=immutable)
    finally:
        try:
            buffer_path.unlink(missing_ok=True)
        except OSError:
            pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ============================================================================
# FEATURE SCALING COMPATIBILITY
# ============================================================================

def fit_scaler(features: np.ndarray) -> FeatureScaler:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise MemoryValidationError("features must be a non-empty two-dimensional matrix.")
    if not np.all(np.isfinite(matrix)):
        raise MemoryValidationError("features contain NaN or infinite values.")
    mean = np.mean(matrix, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(matrix, axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return FeatureScaler(mean=mean, std=std)


def apply_scaler(features: np.ndarray, scaler: Any) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise MemoryValidationError("features must be a one- or two-dimensional matrix.")
    if not hasattr(scaler, "mean") or not hasattr(scaler, "std"):
        raise TypeError("scaler must expose mean and std arrays.")
    mean = np.asarray(scaler.mean, dtype=np.float32).reshape(-1)
    std = np.asarray(scaler.std, dtype=np.float32).reshape(-1)
    if matrix.shape[1] != mean.size or std.size != mean.size:
        raise MemoryValidationError("Feature width does not match scaler width.")
    if not np.all(np.isfinite(matrix)):
        raise MemoryValidationError("Inference features contain non-finite values.")
    transformed = (matrix - mean) / np.where(std < 1e-6, 1.0, std)
    return transformed.astype(np.float32)


def fit_training_dataset_scaler(dataset: Mapping[str, Any], **kwargs: Any) -> Any:
    module = importlib.import_module(f"{__package__}.scaling" if __package__ else "engine.scaling")
    return module.fit_dataset_scaler(dataset, **kwargs)


def apply_training_dataset_scaler(features: Any, scaler: Any, **kwargs: Any) -> np.ndarray:
    module = importlib.import_module(f"{__package__}.scaling" if __package__ else "engine.scaling")
    return module.apply_scaler(features, scaler, **kwargs)


# ============================================================================
# SAFE TRAINING DATA SERIALIZATION
# ============================================================================

def _to_json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MemoryValidationError("Training data contains a non-finite float.")
        return value
    if isinstance(value, np.generic):
        return _to_json_compatible(value.item())
    if isinstance(value, np.ndarray):
        return {
            "__spectline_type__": "ndarray",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "data": _to_json_compatible(value.tolist()),
        }
    if isinstance(value, Path):
        return {"__spectline_type__": "path", "value": str(value)}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__spectline_type__": "dataclass",
            "class_name": type(value).__name__,
            "fields": {
                item.name: _to_json_compatible(getattr(value, item.name))
                for item in fields(value)
            },
        }
    if isinstance(value, Mapping):
        items = list(value.items())
        if all(isinstance(key, str) for key, _ in items) and "__spectline_type__" not in value:
            return {key: _to_json_compatible(child) for key, child in items}
        return {
            "__spectline_type__": "mapping",
            "items": [[_to_json_compatible(key), _to_json_compatible(child)] for key, child in items],
        }
    if isinstance(value, tuple):
        return {"__spectline_type__": "tuple", "items": [_to_json_compatible(item) for item in value]}
    if isinstance(value, (list, set, frozenset)):
        converted = [_to_json_compatible(item) for item in value]
        if isinstance(value, (set, frozenset)):
            return {"__spectline_type__": "set", "items": converted}
        return converted
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return {
            "__spectline_type__": "object_mapping",
            "class_name": type(value).__name__,
            "value": _to_json_compatible(value.to_dict()),
        }
    raise TypeError(f"Unsupported value in Training Data Bundle: {type(value).__name__}.")


def _restore_json_compatible(value: Any) -> Any:
    if isinstance(value, list):
        return [_restore_json_compatible(item) for item in value]
    if not isinstance(value, dict):
        return value
    marker = value.get("__spectline_type__")
    if marker is None:
        return {key: _restore_json_compatible(child) for key, child in value.items()}
    if marker == "ndarray":
        array = np.asarray(value.get("data", []), dtype=value.get("dtype", "float32"))
        shape = tuple(int(item) for item in value.get("shape", array.shape))
        try:
            return array.reshape(shape)
        except ValueError as error:
            raise MemoryIntegrityError("Stored NumPy array has an invalid shape.") from error
    if marker == "path":
        return Path(str(value.get("value", "")))
    if marker == "tuple":
        return tuple(_restore_json_compatible(item) for item in value.get("items", []))
    if marker == "set":
        return set(_restore_json_compatible(item) for item in value.get("items", []))
    if marker == "mapping":
        restored: Dict[Any, Any] = {}
        for pair in value.get("items", []):
            if not isinstance(pair, list) or len(pair) != 2:
                raise MemoryIntegrityError("Stored mapping contains an invalid item.")
            restored[_restore_json_compatible(pair[0])] = _restore_json_compatible(pair[1])
        return restored
    if marker in {"dataclass", "object_mapping"}:
        class_name = str(value.get("class_name", ""))
        raw_fields = value.get("fields") if marker == "dataclass" else value.get("value")
        restored_fields = _restore_json_compatible(raw_fields)
        if not isinstance(restored_fields, Mapping):
            raise MemoryIntegrityError("Stored object fields are malformed.")
        if class_name == "FeatureScaler":
            if "feature_names" in restored_fields or "method" in restored_fields:
                try:
                    scaling_module = importlib.import_module(
                        f"{__package__}.scaling" if __package__ else "engine.scaling"
                    )
                    return scaling_module.scaler_from_serializable(restored_fields)
                except (ImportError, AttributeError, TypeError, ValueError):
                    return FeatureScaler(restored_fields["mean"], restored_fields["std"])
            return FeatureScaler(restored_fields["mean"], restored_fields["std"])
        allowed_classes = {"Candle", "ManualZone", "UserSetup"}
        if class_name not in allowed_classes:
            raise MemoryIntegrityError(f"Unsupported stored dataclass type: {class_name}.")
        module_name = f"{__package__}.data" if __package__ else "engine.data"
        try:
            data_module = importlib.import_module(module_name)
            data_class = getattr(data_module, class_name)
            return data_class(**dict(restored_fields))
        except (ImportError, AttributeError, TypeError) as error:
            raise MemoryIntegrityError(f"Could not restore stored {class_name} data.") from error
    raise MemoryIntegrityError(f"Unknown Training Data Bundle marker: {marker}.")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _to_json_compatible(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _read_gzip_json(path: Path) -> Dict[str, Any]:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as compressed_file:
            payload = json.load(compressed_file)
    except (OSError, EOFError, gzip.BadGzipFile, json.JSONDecodeError) as error:
        raise MemoryIntegrityError(f"Stored artifact is unreadable: {path}") from error
    if not isinstance(payload, dict):
        raise MemoryIntegrityError("Stored artifact envelope must be a dictionary.")
    return payload


def _source_file_record(
    path: Union[str, Path],
    role: str,
    *,
    include_sha256: bool = False,
) -> Dict[str, Any]:
    """Describe a source file without reading large history archives."""
    resolved_path = Path(path).expanduser().resolve()
    record: Dict[str, Any] = {
        "role": str(role),
        "path": str(resolved_path),
    }
    try:
        stat_result = resolved_path.stat()
    except FileNotFoundError:
        record["exists"] = False
        return record
    except OSError as error:
        raise MemoryValidationError(
            f"Could not inspect training source file '{resolved_path}': {error}"
        ) from error

    if not resolved_path.is_file():
        record["exists"] = False
        return record

    record.update(
        {
            "exists": True,
            "size_bytes": int(stat_result.st_size),
            "mtime_ns": int(getattr(stat_result, "st_mtime_ns", stat_result.st_mtime * 1_000_000_000)),
            "ctime_ns": int(getattr(stat_result, "st_ctime_ns", stat_result.st_ctime * 1_000_000_000)),
            "inode": int(getattr(stat_result, "st_ino", 0)),
        }
    )
    if include_sha256:
        try:
            record["sha256"] = _sha256_file(resolved_path)
        except OSError as error:
            raise MemoryValidationError(
                f"Could not hash training source file '{resolved_path}': {error}"
            ) from error
    return record


def _training_engine_module(module_name: str) -> Any:
    package_name = __package__ or "engine"
    return importlib.import_module(f"{package_name}.{module_name}")


def _build_training_source_snapshot(identity: ClientIdentity) -> Dict[str, Any]:
    """Fingerprint every file that can affect prepare_training_data().

    Small configuration/code files are content-hashed. Large CSV/JSONL history
    files use filesystem metadata so every training start does not reread all
    historical bytes just to decide whether a cached bundle can be reused.
    """
    identity_values = _identity_dict(identity)
    market = identity_values["market"]

    data_module = _training_engine_module("data")
    history_module = _training_engine_module("history")
    storage_module = _training_engine_module("storage")
    settings_module = _training_engine_module("settings")

    setup_path_function = getattr(data_module, "setup_path", None)
    chart_path_function = getattr(history_module, "chart_path", None)
    storage_class = getattr(storage_module, "HistoricalStorage", None)
    if not callable(setup_path_function) or not callable(chart_path_function) or not callable(storage_class):
        raise MemoryValidationError(
            "Training source fingerprinting requires data.setup_path, "
            "history.chart_path and storage.HistoricalStorage."
        )

    setup_path = Path(setup_path_function(market, identity=identity)).expanduser().resolve()
    storage = storage_class()
    timeframes = tuple(
        str(value).strip().upper()
        for value in getattr(settings_module, "SUPPORTED_TIMEFRAMES", SUPPORTED_TIMEFRAMES)
    )

    source_files: List[Dict[str, Any]] = [
        _source_file_record(
            setup_path,
            "learning_setups_json",
            include_sha256=True,
        )
    ]

    # Include every runtime-supported candle archive. The current preparation
    # pipeline may use them to select its decision timeframe; metadata checks
    # do not parse or load the candle rows.
    for timeframe in timeframes:
        candle_path = chart_path_function(market, timeframe)
        source_files.append(
            _source_file_record(candle_path, f"candles:{timeframe}")
        )

    # data._load_market_memory() reads the annual JSONL shards below these roots.
    jsonl_suffix = str(getattr(storage_module, "JSONL_SUFFIX", ".jsonl"))
    pattern_dir_name = str(
        getattr(storage_module, "PATTERN_OCCURRENCES_DIRECTORY_NAME", "OCCURRENCES")
    )
    event_dir_name = str(
        getattr(storage_module, "MARKET_EVENTS_DIRECTORY_NAME", "OBSERVATIONS")
    )
    for timeframe in timeframes:
        archive_directories = (
            (
                Path(storage.market_pattern_root)
                / market
                / timeframe
                / pattern_dir_name,
                f"market_patterns:{timeframe}",
            ),
            (
                Path(storage.market_event_root)
                / market
                / timeframe
                / event_dir_name,
                f"market_events:{timeframe}",
            ),
        )
        for archive_directory, role in archive_directories:
            if not archive_directory.is_dir():
                continue
            try:
                archive_paths = sorted(archive_directory.glob(f"*{jsonl_suffix}"))
            except OSError as error:
                raise MemoryValidationError(
                    f"Could not inspect training source directory '{archive_directory}': {error}"
                ) from error
            for archive_path in archive_paths:
                if archive_path.is_file():
                    source_files.append(
                        _source_file_record(archive_path, role)
                    )

    # Training preparation also depends on the logic in these modules.
    code_modules: List[Dict[str, Any]] = []
    for module_name in ("data", "history", "features", "dataset", "storage", "settings"):
        try:
            module = _training_engine_module(module_name)
        except ModuleNotFoundError as error:
            qualified_name = f"{__package__ or 'engine'}.{module_name}"
            if error.name not in {qualified_name, module_name}:
                raise
            code_modules.append({"module": module_name, "available": False})
            continue

        module_path = getattr(module, "__file__", None)
        code_modules.append({"module": module_name, "available": True})
        if module_path:
            source_files.append(
                _source_file_record(
                    module_path,
                    f"engine_code:{module_name}",
                    include_sha256=True,
                )
            )

    # client.py controls identity-specific setup paths and shared chart paths.
    client_module = inspect.getmodule(get_runtime_dir)
    client_path = getattr(client_module, "__file__", None) if client_module else None
    if client_path:
        source_files.append(
            _source_file_record(
                client_path,
                "client_path_resolution_code",
                include_sha256=True,
            )
        )

    source_files.sort(key=lambda item: (str(item.get("role", "")), str(item.get("path", ""))))

    manifest = {
        "fingerprint_schema_version": SOURCE_FINGERPRINT_SCHEMA_VERSION,
        "identity": identity_values,
        "market": market,
        "timeframes": list(timeframes),
        "data_bundle_schema_version": getattr(data_module, "DATA_BUNDLE_SCHEMA_VERSION", None),
        "decision_timeline_schema_version": getattr(data_module, "DECISION_TIMELINE_SCHEMA_VERSION", None),
        "preparation_defaults": {
            "point_in_time_candle_limit": getattr(data_module, "DEFAULT_POINT_IN_TIME_CANDLE_LIMIT", None),
            "no_trade_sample_every": getattr(data_module, "DEFAULT_NO_TRADE_SAMPLE_EVERY", None),
            "no_trade_exclusion_seconds": getattr(data_module, "DEFAULT_NO_TRADE_EXCLUSION_SECONDS", None),
        },
        "timeframe_seconds": dict(getattr(settings_module, "TIMEFRAME_SECONDS", {})),
        "engine_modules": code_modules,
        "source_files": source_files,
    }
    fingerprint = hashlib.sha256(_canonical_json(manifest).encode("utf-8")).hexdigest()
    return {
        "schema_version": SOURCE_FINGERPRINT_SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "manifest": manifest,
    }


# ============================================================================
# TRAINING DATA BUNDLE STORAGE
# ============================================================================

def save_training_data_bundle(
    bundle: Mapping[str, Any],
    *,
    identity: Optional[ClientIdentity] = None,
    bundle_id: Optional[str] = None,
    source_snapshot: Optional[Mapping[str, Any]] = None,
) -> Path:
    if not isinstance(bundle, Mapping):
        raise TypeError("bundle must be a mapping.")
    resolved = _resolve_identity_from_bundle(bundle, identity)
    payload_text = _canonical_json(dict(bundle))
    payload_encoded = json.loads(payload_text)
    payload_hash = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()
    source_metadata: Dict[str, Any] = {}
    if source_snapshot is not None:
        if not isinstance(source_snapshot, Mapping):
            raise TypeError("source_snapshot must be a mapping.")
        source_manifest = source_snapshot.get("manifest")
        if not isinstance(source_manifest, Mapping):
            raise MemoryValidationError("Training source manifest is invalid.")
        source_fingerprint = hashlib.sha256(
            _canonical_json(dict(source_manifest)).encode("utf-8")
        ).hexdigest()
        if (
            int(source_snapshot.get("schema_version", -1)) != SOURCE_FINGERPRINT_SCHEMA_VERSION
            or str(source_snapshot.get("fingerprint", "")) != source_fingerprint
        ):
            raise MemoryIntegrityError("Training source fingerprint is invalid.")
        source_metadata = {
            "source_fingerprint_schema_version": SOURCE_FINGERPRINT_SCHEMA_VERSION,
            "source_fingerprint": source_fingerprint,
            "source_manifest": json.loads(_canonical_json(dict(source_manifest))),
        }
    if bundle_id is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_id = f"bundle_{timestamp}_{uuid.uuid4().hex[:8]}"
    else:
        safe_id = _validate_bundle_id(bundle_id)
    target_path = training_bundle_path(resolved, safe_id)
    envelope = {
        "storage_schema_version": STORAGE_SCHEMA_VERSION,
        "bundle_id": safe_id,
        "identity": _identity_dict(resolved),
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "payload_sha256": payload_hash,
        **source_metadata,
        "bundle": payload_encoded,
    }
    _atomic_write_gzip_json(target_path, envelope, immutable=True)
    return target_path


def _load_training_data_bundle_record(
    bundle_id: str,
    *,
    identity: ClientIdentity,
) -> Tuple[Dict[str, Any], Dict[str, Any], Path]:
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    path = training_bundle_path(identity, bundle_id)
    if not path.is_file():
        raise FileNotFoundError(f"Training Data Bundle was not found: {path}")
    envelope = _read_gzip_json(path)
    if envelope.get("storage_schema_version") not in {1, STORAGE_SCHEMA_VERSION}:
        raise MemoryIntegrityError("Unsupported Training Data Bundle schema version.")
    if envelope.get("identity") != _identity_dict(identity):
        raise PermissionError("Training Data Bundle identity does not match the requested TradingBot.")
    encoded_bundle = envelope.get("bundle")
    if not isinstance(encoded_bundle, dict):
        raise MemoryIntegrityError("Training Data Bundle payload is invalid.")
    canonical_payload = json.dumps(
        encoded_bundle,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    actual_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
    if actual_hash != envelope.get("payload_sha256"):
        raise MemoryIntegrityError("Training Data Bundle failed its integrity check.")
    restored = _restore_json_compatible(encoded_bundle)
    if not isinstance(restored, dict):
        raise MemoryIntegrityError("Restored Training Data Bundle is not a dictionary.")
    if restored.get("identity") is not None and _identity_dict(restored["identity"]) != _identity_dict(identity):
        raise PermissionError("Restored Training Data Bundle identity does not match its storage scope.")
    return restored, envelope, path


def load_training_data_bundle(
    bundle_id: str,
    *,
    identity: ClientIdentity,
) -> Dict[str, Any]:
    """Load a bundle and preserve its existing identity and SHA-256 checks."""
    bundle, _, _ = _load_training_data_bundle_record(
        bundle_id,
        identity=identity,
    )
    return bundle


def load_reusable_training_data_bundle(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
) -> Optional[Tuple[Dict[str, Any], Path]]:
    """Return the newest intact, validated bundle when all tracked inputs match."""
    progress = _PhaseAStorageProgress(progress_callback)
    resolved = _resolve_memory_identity(
        market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )

    progress.update(1, "A0/8 SOURCE CHECK", "Checking whether a reusable Training Data Bundle exists.")
    current_snapshot = _build_training_source_snapshot(resolved)
    result = _find_reusable_training_data_bundle(resolved, current_snapshot)
    if result is not None:
        bundle, loaded_path = result
        progress.update(20, "A8/8 BUNDLE REUSE", "A validated Training Data Bundle was reused.")
        print(
            "[PHASE A] Reusing valid Training Data Bundle | "
            f"file={loaded_path.name}",
            flush=True,
        )
        return bundle, loaded_path

    # Keep a cache miss at the initial progress value. The next orchestration
    # call may continue preparation with the same external progress consumer.
    return None


def list_training_data_bundles(*, identity: ClientIdentity) -> List[Dict[str, Any]]:
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    directory = _bundle_directory(identity)
    if not directory.is_dir():
        return []
    results: List[Dict[str, Any]] = []
    for path in sorted(directory.glob(f"*{DEFAULT_BUNDLE_SUFFIX}")):
        try:
            stat = path.stat()
            checksum = _sha256_file(path)
        except OSError:
            continue
        results.append(
            {
                "bundle_id": path.name[: -len(DEFAULT_BUNDLE_SUFFIX)],
                "filename": path.name,
                "size_bytes": int(stat.st_size),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "file_sha256": checksum,
            }
        )
    return results


def delete_training_data_bundle(bundle_id: str, *, identity: ClientIdentity) -> bool:
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    path = training_bundle_path(identity, bundle_id)
    with _thread_lock(path):
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False


def prepare_and_store_training_data(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
    bundle_id: Optional[str] = None,
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
) -> Tuple[Dict[str, Any], Path]:
    """Reuse or prepare, validate and persist the Phase A Training Data Bundle."""
    progress = _PhaseAStorageProgress(progress_callback)
    resolved = _resolve_memory_identity(
        market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )

    try:
        progress.update(1, "A0/8 SOURCE CHECK", "Checking for an unchanged reusable Training Data Bundle.")
        source_snapshot_before = _build_training_source_snapshot(resolved)
        progress.update(2, "A0/8 SOURCE CHECK", "Training source fingerprint is ready.")

        # Calls without an explicit ID may reuse a valid bundle if all tracked inputs match.
        # Supplying bundle_id preserves the existing force-rebuild behavior.
        if bundle_id is None:
            reusable = _find_reusable_training_data_bundle(resolved, source_snapshot_before)
            if reusable is not None:
                bundle, loaded_path = reusable
                progress.update(20, "A8/8 BUNDLE REUSE", "A validated Training Data Bundle was reused.")
                print(
                    "[PHASE A] Reusing valid Training Data Bundle | "
                    f"file={loaded_path.name}",
                    flush=True,
                )
                return bundle, loaded_path

        print(
            "[BUNDLE] No valid reusable Training Data Bundle found; rebuilding.",
            flush=True,
        )
        progress.update(3, "A1/8 LEARNING DATA", "Preparing Learning records and historical market data.")

        module_name = f"{__package__}.data" if __package__ else "engine.data"
        data_module = importlib.import_module(module_name)
        prepare_function = getattr(data_module, "prepare_training_data", None)
        if not callable(prepare_function):
            raise RuntimeError("engine.data.prepare_training_data is not available.")

        prepare_kwargs: Dict[str, Any] = {"identity": resolved}
        if _function_accepts_keyword(prepare_function, "progress_callback"):
            prepare_kwargs["progress_callback"] = progress.forward_preparation_progress

        bundle = prepare_function(resolved.market, **prepare_kwargs)
        progress.update(16, "A8/8 BUNDLE VALIDATION", "Data preparation completed; checking source consistency.")

        # Refuse to mark a bundle reusable if an input changed while it was built.
        progress.update(17, "A8/8 BUNDLE VALIDATION", "Rechecking source files before persistence.")
        source_snapshot_after = _build_training_source_snapshot(resolved)
        if source_snapshot_before.get("fingerprint") != source_snapshot_after.get("fingerprint"):
            raise MemoryValidationError(
                "Training source data changed while the bundle was being prepared. "
                "Run preparation again to create a consistent bundle."
            )

        progress.update(18, "A8/8 BUNDLE VALIDATION", "Validating the completed Training Data Bundle.")
        validated_bundle = _validate_prepared_training_bundle(bundle)

        progress.update(19, "A8/8 BUNDLE STORAGE", "Saving the validated Training Data Bundle.")
        stored_path = save_training_data_bundle(
            validated_bundle,
            identity=resolved,
            bundle_id=bundle_id,
            source_snapshot=source_snapshot_after,
        )

        progress.update(20, "A8/8 BUNDLE STORAGE", "Training Data Bundle saved successfully.")
        try:
            size_bytes = stored_path.stat().st_size
        except OSError:
            size_bytes = 0
        print(
            "[BUNDLE] Saved validated Training Data Bundle | "
            f"file={stored_path.name} | size={size_bytes} bytes | "
            f"elapsed={progress.elapsed_seconds:.2f}s",
            flush=True,
        )
        return validated_bundle, stored_path

    except Exception as error:
        print(
            f"[PHASE A][ERROR] {progress.current_stage} | "
            f"{type(error).__name__}: {error}",
            flush=True,
        )
        raise


# ============================================================================
# VERSIONED DATASET STORAGE
# ============================================================================

def save_training_dataset(
    dataset: Mapping[str, Any],
    *,
    identity: Optional[ClientIdentity] = None,
    version_id: Optional[str] = None,
    dependencies: Optional[Sequence[Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Any:
    if not isinstance(dataset, Mapping):
        raise TypeError("dataset must be a mapping.")
    resolved = _resolve_identity_from_bundle(dataset, identity)
    dataset_id = str(version_id or dataset.get("dataset_id") or "").strip()
    if not dataset_id:
        dataset_id = f"dataset_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    safe_id = _validate_bundle_id(dataset_id)
    directory = _dataset_directory(resolved)
    path = directory / f"{safe_id}{DEFAULT_DATASET_SUFFIX}"
    encoded_text = _canonical_json(dict(dataset))
    encoded_dataset = json.loads(encoded_text)
    envelope = {
        "storage_schema_version": STORAGE_SCHEMA_VERSION,
        "dataset_id": safe_id,
        "identity": _identity_dict(resolved),
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "payload_sha256": hashlib.sha256(encoded_text.encode("utf-8")).hexdigest(),
        "dataset": encoded_dataset,
    }
    _atomic_write_gzip_json(path, envelope, immutable=True)
    try:
        registry = _version_registry()
        return registry.register_dataset(
            dataset,
            identity=resolved,
            version_id=safe_id,
            artifact_path=path,
            dependencies=dependencies,
            metadata=metadata,
        )
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_training_dataset(
    version_id: str,
    *,
    identity: ClientIdentity,
    require_approved: bool = False,
) -> Dict[str, Any]:
    registry = _version_registry()
    record = registry.get_version("dataset", version_id, identity=identity)
    if require_approved and record.status != "APPROVED":
        raise MemoryVersionError("Requested dataset version is not approved.")
    registry.verify_artifact("dataset", version_id, identity=identity)
    path = Path(record.artifact_uri).resolve()
    envelope = _read_gzip_json(path)
    if envelope.get("storage_schema_version") != STORAGE_SCHEMA_VERSION:
        raise MemoryIntegrityError("Unsupported versioned dataset storage schema.")
    if envelope.get("identity") != _identity_dict(identity):
        raise PermissionError("Dataset identity does not match the requested TradingBot.")
    encoded_dataset = envelope.get("dataset")
    if not isinstance(encoded_dataset, dict):
        raise MemoryIntegrityError("Stored dataset payload is invalid.")
    canonical_payload = json.dumps(
        encoded_dataset,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    expected_hash = envelope.get("payload_sha256")
    if hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest() != expected_hash:
        raise MemoryIntegrityError("Stored dataset payload failed its checksum.")
    restored = _restore_json_compatible(encoded_dataset)
    if not isinstance(restored, dict):
        raise MemoryIntegrityError("Restored dataset payload is not a dictionary.")
    if _identity_dict(restored.get("identity")) != _identity_dict(identity):
        raise PermissionError("Restored dataset identity does not match the requested TradingBot.")
    return restored


def list_dataset_versions(*, identity: ClientIdentity, status: Optional[str] = None) -> List[Dict[str, Any]]:
    records = _version_registry().list_versions("dataset", identity=identity, status=status)
    return [record.to_dict() for record in records]


# ============================================================================
# VERSIONED SCALER STORAGE
# ============================================================================

def _scaler_payload(scaler: Any) -> Dict[str, Any]:
    if isinstance(scaler, Mapping):
        payload = dict(scaler)
    else:
        method = getattr(scaler, "to_dict", None)
        if callable(method):
            payload = dict(method())
        elif hasattr(scaler, "mean") and hasattr(scaler, "std"):
            payload = {
                "mean": np.asarray(scaler.mean).reshape(-1).tolist(),
                "std": np.asarray(scaler.std).reshape(-1).tolist(),
                "method": "standard_legacy",
            }
        else:
            raise TypeError("scaler must be a mapping or expose to_dict().")
    mean = np.asarray(payload.get("mean", []), dtype=np.float64).reshape(-1)
    std = np.asarray(payload.get("std", []), dtype=np.float64).reshape(-1)
    if mean.size == 0 or mean.shape != std.shape or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise MemoryValidationError("Scaler payload contains invalid mean or std arrays.")
    return _to_json_compatible(payload)


def save_scaler_artifact(
    scaler: Any,
    *,
    identity: ClientIdentity,
    version_id: Optional[str] = None,
    dataset_version_id: Optional[str] = None,
    dependencies: Optional[Sequence[Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Any:
    payload = _scaler_payload(scaler)
    dependency_list = list(dependencies or ())
    if dataset_version_id:
        dependency_list.append(
            {
                "artifact_type": "dataset",
                "version_id": dataset_version_id,
                "identity": _identity_dict(identity),
            }
        )
    registry = _version_registry()
    scaler_module = None
    try:
        scaler_module = importlib.import_module(
            f"{__package__}.scaling" if __package__ else "engine.scaling"
        )
    except ImportError:
        pass
    scaler_object = scaler
    if isinstance(scaler, Mapping) and scaler_module is not None:
        scaler_object = scaler_module.scaler_from_serializable(scaler)
    elif scaler_module is not None and not callable(getattr(scaler, "to_dict", None)):
        if "feature_names" in payload:
            scaler_object = scaler_module.scaler_from_serializable(payload)
    return registry.register_scaler(
        scaler_object,
        identity=identity,
        version_id=version_id,
        dependencies=dependency_list,
        metadata=metadata,
    )


def load_scaler_artifact(
    version_id: str,
    *,
    identity: ClientIdentity,
    require_approved: bool = False,
) -> Any:
    registry = _version_registry()
    record = registry.get_version("scaler", version_id, identity=identity)
    if require_approved and record.status != "APPROVED":
        raise MemoryVersionError("Requested scaler version is not approved.")
    registry.verify_artifact("scaler", version_id, identity=identity)
    payload_path = Path(record.artifact_uri).resolve()
    try:
        wrapper = json.loads(payload_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MemoryIntegrityError("Stored scaler artifact is unreadable.") from error
    payload = wrapper.get("artifact_payload") if isinstance(wrapper, dict) else None
    if not isinstance(payload, Mapping):
        raise MemoryIntegrityError("Stored scaler artifact payload is malformed.")
    try:
        module = importlib.import_module(f"{__package__}.scaling" if __package__ else "engine.scaling")
        return module.scaler_from_serializable(payload)
    except (ImportError, AttributeError, TypeError, ValueError):
        return FeatureScaler(payload["mean"], payload["std"])


# ============================================================================
# MODEL CHECKPOINT STORAGE
# ============================================================================

def _model_architecture_metadata(model: nn.Module) -> Tuple[int, List[int]]:
    """Read and validate the autonomous network dimensions."""
    declared_input = getattr(model, "input_size", None)
    if isinstance(declared_input, bool) or declared_input is None:
        raise MemoryValidationError("The autonomous model must expose a positive input_size.")
    try:
        input_size = int(declared_input)
    except (TypeError, ValueError, OverflowError) as error:
        raise MemoryValidationError("The model input_size is invalid.") from error
    if input_size <= 0:
        raise MemoryValidationError("The model input_size must be positive.")

    declared_hidden = getattr(model, "hidden_sizes", None)
    if not isinstance(declared_hidden, Sequence) or isinstance(declared_hidden, (str, bytes)):
        raise MemoryValidationError("The autonomous model must expose three hidden_sizes.")
    hidden_sizes = [int(item) for item in declared_hidden]
    if len(hidden_sizes) != 3 or any(item <= 0 for item in hidden_sizes):
        raise MemoryValidationError("The autonomous model must expose exactly three positive hidden sizes.")

    for head_name in MODEL_OUTPUT_HEADS:
        head = getattr(model, head_name, None)
        if not isinstance(head, nn.Module):
            raise MemoryValidationError(f"The autonomous model is missing its {head_name} output head.")
        output_layer = head if hasattr(head, "out_features") else None
        if output_layer is None:
            output_layer = next(
                (layer for layer in reversed(list(head.modules())) if isinstance(layer, nn.Linear)),
                None,
            )
        expected_width = {
            "action_head": len(ACTION_CLASSES),
            "price_head": len(PRICE_TARGET_FIELDS),
            "outcome_head": 1,
        }[head_name]
        if output_layer is None or int(output_layer.out_features) != expected_width:
            raise MemoryValidationError(f"The autonomous model {head_name} output width is incompatible.")

    if tuple(getattr(model, "action_classes", ())) != tuple(ACTION_CLASSES):
        raise MemoryValidationError("The model action classes do not match the autonomous target schema.")
    if tuple(getattr(model, "price_target_fields", ())) != tuple(PRICE_TARGET_FIELDS):
        raise MemoryValidationError("The model price target fields do not match the autonomous target schema.")
    if str(getattr(model, "price_target_units", "")) != PRICE_TARGET_UNITS:
        raise MemoryValidationError("The model price target units do not match the autonomous target schema.")
    if str(getattr(model, "price_parameterization", "")) != PRICE_PARAMETERIZATION:
        raise MemoryValidationError("The model price parameterization does not match the autonomous target schema.")
    if str(getattr(model, "model_target_schema", "")).strip().upper() != MODEL_TARGET_SCHEMA:
        raise MemoryValidationError("The model does not declare the autonomous target schema.")
    if int(getattr(model, "architecture_version", -1)) != MODEL_FORMAT_VERSION:
        raise MemoryValidationError("The model architecture version is incompatible.")
    return input_size, hidden_sizes


def _model_class_metadata(model: nn.Module) -> Dict[str, Any]:
    model_type = type(model)
    return {
        "model_class_module": str(model_type.__module__),
        "model_class_name": str(model_type.__name__),
    }


def _scaler_for_checkpoint(scaler: Any) -> Tuple[Dict[str, Any], str]:
    """Serialize the feature-aware scaler required by autonomous checkpoints."""
    payload = _scaler_payload(scaler)
    if "feature_names" not in payload or "passthrough_mask" not in payload:
        raise MemoryValidationError(
            "Autonomous models require the versioned engine.scaling.FeatureScaler."
        )
    if str(payload.get("fit_scope", "")).strip().upper() != "TRAIN_SPLIT_ONLY":
        raise MemoryValidationError("The embedded scaler must be fitted on TRAIN rows only.")
    if int(payload.get("fit_sample_count", 0)) <= 0:
        raise MemoryValidationError("The embedded scaler has no valid TRAIN sample count.")
    return payload, "engine_scaling"


def _checkpoint_dependencies(training_summary: Mapping[str, Any], identity: ClientIdentity) -> List[Dict[str, Any]]:
    dependencies: List[Dict[str, Any]] = []
    aliases = (
        ("dataset", ("dataset_version_id", "dataset_id")),
        ("scaler", ("scaler_version_id",)),
        ("pattern_catalog", ("pattern_catalog_version", "catalog_version")),
    )
    for artifact_type, keys in aliases:
        version_id = next((training_summary.get(key) for key in keys if training_summary.get(key)), None)
        if version_id:
            item: Dict[str, Any] = {
                "artifact_type": artifact_type,
                "version_id": str(version_id),
            }
            if artifact_type == "pattern_catalog":
                item["market"] = identity.market
            else:
                item["identity"] = _identity_dict(identity)
            dependencies.append(item)
    return dependencies

def _checkpoint_feature_metadata(
    scaler_payload: Mapping[str, Any],
    training_summary: Mapping[str, Any],
    input_size: int,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build and validate the ordered feature contract embedded in a checkpoint."""
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping.")
    metadata_payload = metadata or {}

    def read_names(source: Mapping[str, Any], source_name: str) -> Tuple[str, ...]:
        raw_names = source.get("feature_names")
        if not isinstance(raw_names, Sequence) or isinstance(raw_names, (str, bytes)):
            raise MemoryValidationError(f"{source_name} feature_names must be a sequence.")
        names = tuple(str(item).strip() for item in raw_names)
        if len(names) != input_size:
            raise MemoryValidationError(f"{source_name} feature count does not match model input_size.")
        if any(not item for item in names) or len(set(names)) != len(names):
            raise MemoryValidationError(f"{source_name} feature names are empty or duplicated.")
        return names

    scaler_names = read_names(scaler_payload, "Scaler")
    summary_names = read_names(training_summary, "Training summary")
    if scaler_names != summary_names:
        raise MemoryIntegrityError("Scaler feature order does not match training summary feature order.")

    feature_hashes = []
    for source in (scaler_payload, training_summary, metadata_payload):
        value = source.get("feature_schema_hash")
        if value is not None and str(value).strip():
            feature_hashes.append(str(value).strip().lower())
    if not feature_hashes:
        raise MemoryValidationError("The autonomous checkpoint requires a feature schema SHA-256.")
    if len(set(feature_hashes)) != 1:
        raise MemoryIntegrityError("Scaler, training summary and model metadata use different feature schema hashes.")

    calculated_hash = hashlib.sha256("\n".join(scaler_names).encode("utf-8")).hexdigest()
    feature_schema_hash = feature_hashes[0]
    if feature_schema_hash != calculated_hash:
        raise MemoryIntegrityError("Feature names do not match the declared feature schema hash.")

    raw_timeframes = scaler_payload.get("timeframe_order")
    if not isinstance(raw_timeframes, Sequence) or isinstance(raw_timeframes, (str, bytes)):
        raise MemoryValidationError("Scaler timeframe_order must be a sequence.")
    timeframe_order = tuple(str(item).strip().upper() for item in raw_timeframes)
    expected_timeframes = tuple(str(item).strip().upper() for item in MODEL_INPUT_TIMEFRAME_ORDER)
    if timeframe_order != expected_timeframes:
        raise MemoryIntegrityError("Scaler timeframe order does not match the configured model feature order.")

    feature_dtype = str(scaler_payload.get("feature_dtype", "")).strip().lower()
    if feature_dtype != "float32":
        raise MemoryValidationError("Autonomous model features must use float32.")

    feature_schema_version = scaler_payload.get("feature_schema_version")
    if feature_schema_version is None or int(feature_schema_version) <= 0:
        raise MemoryValidationError("Scaler feature_schema_version is missing or invalid.")
    feature_schema_kind = str(scaler_payload.get("feature_schema_kind", "")).strip().upper()
    if not feature_schema_kind:
        raise MemoryValidationError("Scaler feature_schema_kind is missing.")

    return {
        "feature_names": list(scaler_names),
        "feature_order": list(scaler_names),
        "feature_schema_hash": feature_schema_hash,
        "feature_schema_version": int(feature_schema_version),
        "feature_schema_kind": feature_schema_kind,
        "timeframe_order": list(timeframe_order),
        "feature_dtype": feature_dtype,
    }


def _safe_torch_load(path: Path) -> Dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise MemoryIntegrityError(f"Model checkpoint could not be read: {path}") from error
    if not isinstance(checkpoint, dict):
        raise MemoryIntegrityError("Model checkpoint is not a valid dictionary.")
    return checkpoint


def save_model(
    market: str,
    model: nn.Module,
    scaler: Any,
    training_summary: Dict[str, Any],
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
    version_id: Optional[str] = None,
    dependencies: Optional[Sequence[Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    register_version: bool = True,
    scaler_version_id: Optional[str] = None,
    dataset_version_id: Optional[str] = None,
) -> Path:
    """Persist one immutable autonomous model checkpoint and its dependencies."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module instance.")
    if not isinstance(training_summary, dict):
        raise TypeError("training_summary must be a dictionary.")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping.")

    resolved = _resolve_memory_identity(
        market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    input_size, hidden_sizes = _model_architecture_metadata(model)
    scaler_payload, scaler_format = _scaler_for_checkpoint(scaler)
    if scaler_format != "engine_scaling":
        raise MemoryValidationError("Autonomous checkpoints require the versioned engine scaler.")

    model_version_id = _validate_bundle_id(
        version_id or f"model_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    )
    summary_payload = _to_json_compatible(training_summary)
    if not isinstance(summary_payload, dict):
        raise MemoryValidationError("training_summary must serialize to a dictionary.")

    supplied_metadata = dict(metadata or {})
    summary_target = str(summary_payload.get("model_target_schema", "")).strip().upper()
    model_target = str(getattr(model, "model_target_schema", "")).strip().upper()
    metadata_target = str(supplied_metadata.get("model_target_schema", summary_target)).strip().upper()
    if summary_target != MODEL_TARGET_SCHEMA or model_target != MODEL_TARGET_SCHEMA or metadata_target != MODEL_TARGET_SCHEMA:
        raise MemoryValidationError("Only the autonomous WAIT/BUY/SELL target schema can be saved by this model writer.")

    raw_format = summary_payload.get("model_format_version", MODEL_FORMAT_VERSION)
    if isinstance(raw_format, bool):
        raise MemoryValidationError("model_format_version must be an integer.")
    try:
        model_format_version = int(raw_format)
    except (TypeError, ValueError, OverflowError) as error:
        raise MemoryValidationError("model_format_version must be an integer.") from error
    if model_format_version != MODEL_FORMAT_VERSION:
        raise MemoryValidationError("Training summary uses an incompatible model format version.")
    if supplied_metadata.get("model_format_version", MODEL_FORMAT_VERSION) != MODEL_FORMAT_VERSION:
        raise MemoryValidationError("Model metadata uses an incompatible model format version.")

    feature_metadata = _checkpoint_feature_metadata(
        scaler_payload,
        summary_payload,
        input_size,
        supplied_metadata,
    )
    if len(feature_metadata["feature_names"]) != input_size:
        raise MemoryValidationError("Feature width does not match the neural network input_size.")

    scaler_mean = np.asarray(scaler_payload.get("mean", []), dtype=np.float64).reshape(-1)
    scaler_std = np.asarray(scaler_payload.get("std", []), dtype=np.float64).reshape(-1)
    if scaler_mean.size != input_size or scaler_std.size != input_size:
        raise MemoryValidationError("Scaler dimensions do not match model input_size.")
    if not np.all(np.isfinite(scaler_mean)) or not np.all(np.isfinite(scaler_std)) or np.any(scaler_std <= 0.0):
        raise MemoryValidationError("Scaler statistics must be finite and strictly positive.")

    action_classes = tuple(getattr(model, "action_classes", ()))
    price_fields = tuple(getattr(model, "price_target_fields", ()))
    if action_classes != tuple(ACTION_CLASSES) or price_fields != tuple(PRICE_TARGET_FIELDS):
        raise MemoryValidationError("Model output labels do not match the autonomous target contract.")

    raw_threshold = summary_payload.get(
        "action_confidence_threshold",
        summary_payload.get("classification_threshold", DEFAULT_ACTION_CONFIDENCE_THRESHOLD),
    )
    if raw_threshold is None:
        raw_threshold = DEFAULT_ACTION_CONFIDENCE_THRESHOLD
    if isinstance(raw_threshold, bool):
        raise MemoryValidationError("action_confidence_threshold must be numeric.")
    try:
        confidence_threshold = float(raw_threshold)
    except (TypeError, ValueError, OverflowError) as error:
        raise MemoryValidationError("action_confidence_threshold must be numeric.") from error
    if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
        raise MemoryValidationError("action_confidence_threshold must be between 0 and 1.")

    model_class_metadata = _model_class_metadata(model)
    model_architecture = {
        **model_class_metadata,
        "architecture_version": MODEL_FORMAT_VERSION,
        "input_size": input_size,
        "hidden_sizes": list(hidden_sizes),
        "heads": {
            "action": list(ACTION_CLASSES),
            "price": list(PRICE_TARGET_FIELDS),
            "outcome": OUTCOME_TARGET_NAME,
        },
        "price_target_units": PRICE_TARGET_UNITS,
        "price_parameterization": PRICE_PARAMETERIZATION,
    }
    inference_metadata = {
        "schema_version": INFERENCE_METADATA_VERSION,
        "model_format_version": MODEL_FORMAT_VERSION,
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "action_classes": list(ACTION_CLASSES),
        "action_to_index": dict(ACTION_TO_INDEX),
        "price_target_fields": list(PRICE_TARGET_FIELDS),
        "price_target_units": PRICE_TARGET_UNITS,
        "price_parameterization": PRICE_PARAMETERIZATION,
        "outcome_target": OUTCOME_TARGET_NAME,
        "model_output_heads": list(MODEL_OUTPUT_HEADS),
        "action_confidence_threshold": confidence_threshold,
        "classification_threshold": confidence_threshold,
        "input_size": input_size,
        "hidden_sizes": list(hidden_sizes),
        **model_class_metadata,
        **feature_metadata,
        "timeframes": list(SUPPORTED_TIMEFRAMES),
        "lookback_by_timeframe": dict(LOOKBACK_BY_TIMEFRAME),
    }

    resolved_dataset_version = dataset_version_id or next(
        (summary_payload.get(key) for key in ("dataset_version_id", "dataset_id") if summary_payload.get(key)),
        None,
    )
    resolved_scaler_version = scaler_version_id or summary_payload.get("scaler_version_id")
    if register_version and not resolved_dataset_version:
        raise MemoryValidationError("Versioned autonomous models must reference their immutable training dataset.")

    if register_version and not resolved_scaler_version:
        resolved_scaler_version = (
            f"scaler_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
        )
        save_scaler_artifact(
            scaler,
            identity=resolved,
            version_id=resolved_scaler_version,
            dataset_version_id=str(resolved_dataset_version) if resolved_dataset_version else None,
            metadata={
                "created_for_model_version": model_version_id,
                "model_target_schema": MODEL_TARGET_SCHEMA,
                "model_format_version": MODEL_FORMAT_VERSION,
                "feature_schema_hash": feature_metadata["feature_schema_hash"],
                "fit_scope": scaler_payload.get("fit_scope"),
            },
        )
    elif register_version and resolved_scaler_version:
        try:
            scaler_record = _version_registry().get_version(
                "scaler",
                str(resolved_scaler_version),
                identity=resolved,
            )
            if scaler_record.status not in {"VALIDATED", "APPROVED"}:
                raise MemoryVersionError("The referenced scaler version is not validated or approved.")
        except Exception as error:
            raise MemoryVersionError(
                "The referenced scaler version is not registered and validated for this TradingBot."
            ) from error

    if resolved_scaler_version:
        summary_payload["scaler_version_id"] = str(resolved_scaler_version)
    if resolved_dataset_version:
        summary_payload["dataset_version_id"] = str(resolved_dataset_version)
    summary_payload["model_target_schema"] = MODEL_TARGET_SCHEMA
    summary_payload["model_format_version"] = MODEL_FORMAT_VERSION
    summary_payload["action_classes"] = list(ACTION_CLASSES)
    summary_payload["action_to_index"] = dict(ACTION_TO_INDEX)
    summary_payload["price_target_fields"] = list(PRICE_TARGET_FIELDS)
    summary_payload["price_target_units"] = PRICE_TARGET_UNITS
    summary_payload["price_parameterization"] = PRICE_PARAMETERIZATION
    summary_payload["action_confidence_threshold"] = confidence_threshold
    summary_payload["classification_threshold"] = confidence_threshold

    state = model.state_dict()
    model_state: Dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            raise MemoryValidationError(f"Model state entry {name!r} is not a tensor.")
        cpu_tensor = tensor.detach().cpu().contiguous().clone()
        if torch.is_floating_point(cpu_tensor) and not torch.isfinite(cpu_tensor).all():
            raise MemoryValidationError(f"Model state entry {name!r} contains non-finite values.")
        model_state[str(name)] = cpu_tensor

    checkpoint = {
        "checkpoint_schema_version": MODEL_CHECKPOINT_SCHEMA_VERSION,
        "identity": _identity_dict(resolved),
        "market": resolved.market,
        "model_state": model_state,
        "input_size": input_size,
        "hidden_sizes": list(hidden_sizes),
        "model_config": {
            "input_size": input_size,
            "hidden_1": hidden_sizes[0],
            "hidden_2": hidden_sizes[1],
            "hidden_3": hidden_sizes[2],
        },
        **model_class_metadata,
        "model_architecture": model_architecture,
        **feature_metadata,
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "target_schema": MODEL_TARGET_SCHEMA,
        "model_format_version": MODEL_FORMAT_VERSION,
        "format_version": MODEL_FORMAT_VERSION,
        "action_classes": list(ACTION_CLASSES),
        "action_to_index": dict(ACTION_TO_INDEX),
        "price_target_fields": list(PRICE_TARGET_FIELDS),
        "price_target_units": PRICE_TARGET_UNITS,
        "price_parameterization": PRICE_PARAMETERIZATION,
        "outcome_target": OUTCOME_TARGET_NAME,
        "model_output_heads": list(MODEL_OUTPUT_HEADS),
        "action_confidence_threshold": confidence_threshold,
        "classification_threshold": confidence_threshold,
        "inference_metadata_version": INFERENCE_METADATA_VERSION,
        "inference_metadata": inference_metadata,
        "scaler": scaler_payload,
        "scaler_format": scaler_format,
        "scaler_embedded": True,
        "feature_mean": scaler_payload.get("mean"),
        "feature_std": scaler_payload.get("std"),
        "scaler_version_id": str(resolved_scaler_version) if resolved_scaler_version else None,
        "dataset_version_id": str(resolved_dataset_version) if resolved_dataset_version else None,
        "timeframes": list(SUPPORTED_TIMEFRAMES),
        "lookback_by_timeframe": dict(LOOKBACK_BY_TIMEFRAME),
        "training_summary": summary_payload,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_version_id": model_version_id,
    }

    directory = Path(get_runtime_dir(resolved)).expanduser().resolve() / "MODEL_STAGING"
    directory.mkdir(parents=True, exist_ok=True)
    temporary_path = directory / f"{model_version_id}.pth"
    if temporary_path.exists():
        raise FileExistsError(f"Model version checkpoint already exists: {temporary_path}")

    staged_temp: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{model_version_id}.",
            suffix=".tmp",
            dir=directory,
            delete=False,
        ) as temporary_file:
            staged_temp = Path(temporary_file.name)
        torch.save(checkpoint, staged_temp)
        with staged_temp.open("rb+") as file_handle:
            os.fsync(file_handle.fileno())
        try:
            os.chmod(staged_temp, 0o600)
        except OSError:
            pass
        os.link(staged_temp, temporary_path)
    except Exception:
        if staged_temp is not None:
            staged_temp.unlink(missing_ok=True)
        raise
    finally:
        if staged_temp is not None:
            staged_temp.unlink(missing_ok=True)

    if not register_version:
        legacy_path = _legacy_model_path(resolved)
        if legacy_path.exists():
            raise FileExistsError(
                f"The legacy model path already exists and will not be overwritten: {legacy_path}"
            )
        _atomic_write_bytes(legacy_path, temporary_path.read_bytes(), immutable=True)
        temporary_path.unlink(missing_ok=True)
        return legacy_path

    dependency_list = list(dependencies or ())
    dependency_list.extend(_checkpoint_dependencies(summary_payload, resolved))
    model_metadata = dict(supplied_metadata)
    model_metadata.update(
        {
            "input_size": input_size,
            "hidden_sizes": list(hidden_sizes),
            "model_class": model_class_metadata,
            "model_format_version": MODEL_FORMAT_VERSION,
            "model_target_schema": MODEL_TARGET_SCHEMA,
            "action_classes": list(ACTION_CLASSES),
            "price_target_fields": list(PRICE_TARGET_FIELDS),
            "price_target_units": PRICE_TARGET_UNITS,
            "price_parameterization": PRICE_PARAMETERIZATION,
            "model_output_heads": list(MODEL_OUTPUT_HEADS),
            "scaler_format": scaler_format,
            "scaler_version_id": resolved_scaler_version,
            "dataset_version_id": resolved_dataset_version,
            "feature_schema_hash": feature_metadata["feature_schema_hash"],
            "training_summary_hash": hashlib.sha256(
                json.dumps(summary_payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
            ).hexdigest(),
        }
    )
    try:
        record = _version_registry().register_model(
            temporary_path,
            identity=resolved,
            version_id=model_version_id,
            dependencies=dependency_list,
            metadata=model_metadata,
        )
    except Exception as error:
        raise MemoryVersionError(
            "The checkpoint was staged but could not be registered as an immutable model version."
        ) from error
    finally:
        temporary_path.unlink(missing_ok=True)
    return Path(record.artifact_uri).resolve()


def _load_model_class(checkpoint: Mapping[str, Any]) -> Any:
    module_name = str(checkpoint.get("model_class_module", "engine.model"))
    class_name = str(checkpoint.get("model_class_name", "TradingMicroModel"))
    allowed_modules = {"engine.model", f"{__package__}.model" if __package__ else "engine.model"}
    if module_name not in allowed_modules or class_name != "TradingMicroModel":
        raise MemoryValidationError("Checkpoint model class is not on the autonomous model allowlist.")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        raise RuntimeError("The checkpoint model module is not available.") from error
    model_class = getattr(module, class_name, None)
    if model_class is None or not inspect.isclass(model_class) or not issubclass(model_class, nn.Module):
        raise MemoryValidationError("Checkpoint model class is unavailable or invalid.")
    return model_class


def _instantiate_model(checkpoint: Mapping[str, Any]) -> nn.Module:
    """Recreate the exact autonomous architecture and load its tensor state."""
    _validate_checkpoint_schema(checkpoint)
    model_class = _load_model_class(checkpoint)
    input_size = int(checkpoint.get("input_size", 0))
    if input_size <= 0:
        raise MemoryIntegrityError("Checkpoint input_size is invalid.")
    hidden_sizes = checkpoint.get("hidden_sizes", [])
    if not isinstance(hidden_sizes, Sequence) or isinstance(hidden_sizes, (str, bytes)):
        raise MemoryIntegrityError("Checkpoint hidden_sizes metadata is invalid.")
    hidden_values = [int(item) for item in hidden_sizes]
    if len(hidden_values) != 3 or any(item <= 0 for item in hidden_values):
        raise MemoryIntegrityError("Checkpoint must declare exactly three positive hidden sizes.")

    model_config = checkpoint.get("model_config", {})
    if not isinstance(model_config, Mapping):
        raise MemoryIntegrityError("Checkpoint model_config metadata is invalid.")
    expected_config = {
        "input_size": input_size,
        "hidden_1": hidden_values[0],
        "hidden_2": hidden_values[1],
        "hidden_3": hidden_values[2],
    }
    if model_config and any(int(model_config.get(key, -1)) != value for key, value in expected_config.items()):
        raise MemoryIntegrityError("Checkpoint model_config conflicts with its architecture metadata.")

    try:
        model = model_class(**expected_config)
        state = checkpoint.get("model_state")
        if not isinstance(state, Mapping) or not state:
            raise MemoryIntegrityError("Checkpoint model_state is missing or invalid.")
        required_prefixes = tuple(f"{head}." for head in MODEL_OUTPUT_HEADS)
        state_keys = tuple(str(key) for key in state)
        missing_heads = [prefix[:-1] for prefix in required_prefixes if not any(key.startswith(prefix) for key in state_keys)]
        if missing_heads:
            raise MemoryIntegrityError("Checkpoint is missing autonomous output heads: " + ", ".join(missing_heads))
        model.load_state_dict(state, strict=True)
    except MemoryErrorBase:
        raise
    except Exception as error:
        raise MemoryIntegrityError(
            "The saved checkpoint architecture is incompatible with the installed autonomous model."
        ) from error

    if str(getattr(model, "model_target_schema", "")).upper() != MODEL_TARGET_SCHEMA:
        raise MemoryIntegrityError("Restored model declares an incompatible target schema.")
    if int(getattr(model, "architecture_version", -1)) != MODEL_FORMAT_VERSION:
        raise MemoryIntegrityError("Restored model architecture version is incompatible.")
    model.eval()
    return model


def _restore_checkpoint_scaler(checkpoint: Mapping[str, Any]) -> Any:
    payload = checkpoint.get("scaler")
    if not isinstance(payload, Mapping) or checkpoint.get("scaler_format") != "engine_scaling":
        raise MemoryIntegrityError("Autonomous checkpoint must contain a versioned engine scaler.")
    try:
        module_name = f"{__package__}.scaling" if __package__ else "engine.scaling"
        module = importlib.import_module(module_name)
        scaler = module.scaler_from_serializable(payload)
    except Exception as error:
        raise MemoryIntegrityError("Embedded autonomous scaler could not be restored.") from error
    return scaler


def _validate_checkpoint_schema(checkpoint: Mapping[str, Any]) -> None:
    """Reject incompatible or legacy binary checkpoints before model construction."""
    if not isinstance(checkpoint, Mapping):
        raise MemoryIntegrityError("Model checkpoint must be a mapping.")
    format_version = checkpoint.get("format_version", checkpoint.get("model_format_version"))
    try:
        normalized_format = int(format_version)
    except (TypeError, ValueError, OverflowError) as error:
        raise MemoryVersionError("Model checkpoint has no valid format version.") from error
    if normalized_format != MODEL_FORMAT_VERSION:
        raise MemoryVersionError(
            f"Model format {normalized_format} is incompatible; expected {MODEL_FORMAT_VERSION}. Re-train the model."
        )
    try:
        stored_model_format = int(checkpoint.get("model_format_version", -1))
        checkpoint_schema_version = int(checkpoint.get("checkpoint_schema_version", -1))
    except (TypeError, ValueError, OverflowError) as error:
        raise MemoryVersionError("Checkpoint version metadata is malformed.") from error
    if stored_model_format != MODEL_FORMAT_VERSION:
        raise MemoryIntegrityError("Checkpoint model_format_version is missing or inconsistent.")
    if checkpoint_schema_version != MODEL_CHECKPOINT_SCHEMA_VERSION:
        raise MemoryVersionError("Unsupported autonomous checkpoint storage schema.")

    summary = checkpoint.get("training_summary", {})
    inference_metadata = checkpoint.get("inference_metadata", {})
    architecture = checkpoint.get("model_architecture", {})
    for name, value in (("training_summary", summary), ("inference_metadata", inference_metadata), ("model_architecture", architecture)):
        if not isinstance(value, Mapping):
            raise MemoryIntegrityError(f"Checkpoint {name} metadata is malformed.")

    target_values = (
        checkpoint.get("model_target_schema"),
        checkpoint.get("target_schema"),
        summary.get("model_target_schema"),
        inference_metadata.get("model_target_schema"),
    )
    if any(str(value or "").strip().upper() != MODEL_TARGET_SCHEMA for value in target_values):
        raise MemoryVersionError("Checkpoint does not use the autonomous WAIT/BUY/SELL target schema.")

    contracts = (
        ("action_classes", list(ACTION_CLASSES)),
        ("action_to_index", dict(ACTION_TO_INDEX)),
        ("price_target_fields", list(PRICE_TARGET_FIELDS)),
        ("price_target_units", PRICE_TARGET_UNITS),
        ("price_parameterization", PRICE_PARAMETERIZATION),
        ("outcome_target", OUTCOME_TARGET_NAME),
        ("model_output_heads", list(MODEL_OUTPUT_HEADS)),
    )
    for key, expected in contracts:
        if checkpoint.get(key) != expected or inference_metadata.get(key) != expected:
            raise MemoryIntegrityError(f"Checkpoint {key} contract is missing or incompatible.")
        if key in {"action_classes", "price_target_fields"} and summary.get(key) != expected:
            raise MemoryIntegrityError(f"Training summary {key} contract is incompatible.")

    if int(inference_metadata.get("schema_version", -1)) != INFERENCE_METADATA_VERSION:
        raise MemoryVersionError("Unsupported inference metadata schema version.")
    if int(checkpoint.get("inference_metadata_version", -1)) != INFERENCE_METADATA_VERSION:
        raise MemoryVersionError("Checkpoint inference metadata version is incompatible.")

    if architecture.get("architecture_version") != MODEL_FORMAT_VERSION:
        raise MemoryIntegrityError("Nested model architecture version is inconsistent.")
    if architecture.get("heads") != {
        "action": list(ACTION_CLASSES),
        "price": list(PRICE_TARGET_FIELDS),
        "outcome": OUTCOME_TARGET_NAME,
    }:
        raise MemoryIntegrityError("Nested model output head contract is incompatible.")


def _load_versioned_checkpoint(
    market: str,
    identity: ClientIdentity,
    version_id: Optional[str],
    require_approved: bool,
) -> Tuple[Path, Dict[str, Any], Optional[Any]]:
    registry = _version_registry()
    if version_id is None:
        record = registry.latest_approved("model", identity=identity)
        if record is None:
            raise FileNotFoundError("No approved model version is registered for this TradingBot.")
    else:
        record = registry.get_version("model", version_id, identity=identity)
        if require_approved and record.status != "APPROVED":
            raise MemoryVersionError("Requested model version is not approved.")
    verification = registry.verify_artifact("model", record.version_id, identity=identity)
    if not verification.get("valid", False):
        raise MemoryIntegrityError("Registered model artifact failed its integrity check.")
    path = Path(record.artifact_uri).resolve()
    checkpoint = _safe_torch_load(path)
    return path, checkpoint, record


def _validate_loaded_model_and_scaler(
    checkpoint: Mapping[str, Any],
    model: nn.Module,
    scaler: Any,
) -> Tuple[Tuple[str, ...], str]:
    """Verify feature order, scaler provenance and model dimensions as one contract."""
    input_size = int(checkpoint.get("input_size", 0))
    if input_size <= 0 or int(getattr(model, "input_size", -1)) != input_size:
        raise MemoryIntegrityError("Stored model input_size is invalid or inconsistent.")

    mean = np.asarray(getattr(scaler, "mean", []), dtype=np.float64).reshape(-1)
    std = np.asarray(getattr(scaler, "std", []), dtype=np.float64).reshape(-1)
    if mean.size != input_size or std.size != input_size:
        raise MemoryIntegrityError("Embedded scaler dimensions do not match model input_size.")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0.0):
        raise MemoryIntegrityError("Embedded scaler statistics are invalid.")

    feature_names = tuple(str(item).strip() for item in checkpoint.get("feature_names", ()))
    summary = checkpoint.get("training_summary", {})
    inference_metadata = checkpoint.get("inference_metadata", {})
    if not feature_names or len(feature_names) != input_size or any(not item for item in feature_names):
        raise MemoryIntegrityError("Checkpoint feature_names do not match model input_size.")
    if len(set(feature_names)) != len(feature_names):
        raise MemoryIntegrityError("Checkpoint feature_names contain duplicates.")
    if tuple(summary.get("feature_names", ())) != feature_names:
        raise MemoryIntegrityError("Training summary feature order differs from the checkpoint.")
    if tuple(inference_metadata.get("feature_names", ())) != feature_names:
        raise MemoryIntegrityError("Inference metadata feature order differs from the checkpoint.")

    scaler_names = tuple(str(item) for item in (getattr(scaler, "feature_names", ()) or ()))
    if scaler_names != feature_names:
        raise MemoryIntegrityError("Embedded scaler feature order does not match model feature order.")
    if str(getattr(scaler, "fit_scope", "")).upper() != "TRAIN_SPLIT_ONLY":
        raise MemoryIntegrityError("Embedded scaler was not fitted exclusively on TRAIN rows.")
    if int(getattr(scaler, "fit_sample_count", 0)) <= 0:
        raise MemoryIntegrityError("Embedded scaler has no valid TRAIN sample count.")

    feature_hash = hashlib.sha256("\n".join(feature_names).encode("utf-8")).hexdigest()
    checkpoint_hash = str(checkpoint.get("feature_schema_hash", "")).strip().lower()
    summary_hash = str(summary.get("feature_schema_hash", "")).strip().lower()
    inference_hash = str(inference_metadata.get("feature_schema_hash", "")).strip().lower()
    scaler_hash = str(getattr(scaler, "feature_schema_hash", "") or "").strip().lower()
    if any(value != feature_hash for value in (checkpoint_hash, summary_hash, inference_hash, scaler_hash)):
        raise MemoryIntegrityError("Checkpoint and scaler feature schema hashes do not match the ordered feature names.")

    timeframe_order = tuple(str(item).strip().upper() for item in getattr(scaler, "timeframe_order", ()))
    checkpoint_timeframes = tuple(str(item).strip().upper() for item in checkpoint.get("timeframe_order", ()))
    if timeframe_order != tuple(MODEL_INPUT_TIMEFRAME_ORDER) or checkpoint_timeframes != timeframe_order:
        raise MemoryIntegrityError("Scaler timeframe order does not match the checkpoint feature contract.")
    if tuple(str(item).strip().upper() for item in inference_metadata.get("timeframe_order", ())) != timeframe_order:
        raise MemoryIntegrityError("Inference metadata timeframe order does not match the embedded scaler.")
    scaler_feature_dtype = str(getattr(scaler, "feature_dtype", "")).strip().lower()
    checkpoint_feature_dtype = str(checkpoint.get("feature_dtype", "")).strip().lower()
    if scaler_feature_dtype != "float32" or checkpoint_feature_dtype != scaler_feature_dtype:
        raise MemoryIntegrityError("Embedded scaler and checkpoint feature dtype do not match float32.")
    scaler_schema_version = int(getattr(scaler, "feature_schema_version", 0))
    checkpoint_schema_version = int(checkpoint.get("feature_schema_version", 0))
    if scaler_schema_version <= 0 or checkpoint_schema_version != scaler_schema_version:
        raise MemoryIntegrityError("Embedded scaler and checkpoint feature schema versions do not match.")
    scaler_schema_kind = str(getattr(scaler, "feature_schema_kind", "")).strip().upper()
    checkpoint_schema_kind = str(checkpoint.get("feature_schema_kind", "")).strip().upper()
    if not scaler_schema_kind or checkpoint_schema_kind != scaler_schema_kind:
        raise MemoryIntegrityError("Embedded scaler and checkpoint feature schema kinds do not match.")

    declared_hidden = tuple(int(item) for item in checkpoint.get("hidden_sizes", ()))
    model_hidden = tuple(int(item) for item in getattr(model, "hidden_sizes", ()))
    if declared_hidden != model_hidden or len(model_hidden) != 3:
        raise MemoryIntegrityError("Restored model hidden sizes do not match checkpoint metadata.")
    return feature_names, feature_hash


def load_model(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
    version_id: Optional[str] = None,
    model_filename: Optional[str] = None,
    require_approved: Optional[bool] = None,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """Load one compatible autonomous .pth checkpoint and its embedded scaler."""
    resolved = _resolve_memory_identity(
        market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    if require_approved is None:
        require_approved = True
    if version_id is not None and model_filename is not None:
        raise ValueError("Specify either version_id or model_filename, not both.")

    checkpoint: Dict[str, Any]
    selected_path: Path
    version_record = None

    if model_filename is not None:
        filename = _validate_bundle_id(Path(str(model_filename)).name)
        if Path(filename).suffix.lower() != ".pth" or filename != str(model_filename):
            raise MemoryValidationError("model_filename must be a plain .pth filename.")
        model_root = model_dir(resolved.market, identity=resolved).resolve()
        candidate_path = model_root / filename
        if candidate_path.is_symlink():
            raise MemoryIntegrityError("Symbolic-link model files are not allowed.")
        selected_path = candidate_path.resolve()
        if selected_path.parent != model_root or not selected_path.is_file():
            raise FileNotFoundError(f"Requested model file was not found: {filename}")
        checkpoint = _safe_torch_load(selected_path)
        registered_id = str(checkpoint.get("model_version_id", "")).strip()
        if registered_id:
            try:
                registry = _version_registry()
                candidate_record = registry.get_version("model", registered_id, identity=resolved)
            except (FileNotFoundError, LookupError):
                version_record = None
            else:
                candidate_record_path = Path(candidate_record.artifact_uri).resolve()
                if candidate_record_path != selected_path:
                    raise MemoryIntegrityError(
                        "Selected model file does not match the immutable registry artifact path."
                    )
                verification = registry.verify_artifact("model", registered_id, identity=resolved)
                if not verification.get("valid", False):
                    raise MemoryIntegrityError("Selected model file failed registry integrity verification.")
                version_record = candidate_record
        if require_approved and (version_record is None or version_record.status != "APPROVED"):
            raise MemoryVersionError("The selected .pth model is not registered as APPROVED.")
    else:
        try:
            selected_path, checkpoint, version_record = _load_versioned_checkpoint(
                resolved.market,
                resolved,
                version_id,
                bool(require_approved),
            )
        except FileNotFoundError:
            if version_id is not None:
                raise
            selected_path = _legacy_model_path(resolved)
            if not selected_path.is_file():
                raise FileNotFoundError(
                    f"No approved or legacy model exists for {resolved.as_dict()}."
                )
            checkpoint = _safe_torch_load(selected_path)
            if require_approved and str((checkpoint.get("approval") or {}).get("status", "")).upper() != "APPROVED":
                raise MemoryVersionError("The legacy model checkpoint has no approved status.")

    stored_identity = checkpoint.get("identity")
    if stored_identity != _identity_dict(resolved):
        raise PermissionError("Model checkpoint identity does not match the requested TradingBot.")
    if str(checkpoint.get("market", "")).strip().upper() != resolved.market:
        raise MemoryIntegrityError("Model checkpoint market does not match its identity.")

    _validate_checkpoint_schema(checkpoint)
    model = _instantiate_model(checkpoint)
    scaler = _restore_checkpoint_scaler(checkpoint)
    feature_names, checkpoint_schema_hash = _validate_loaded_model_and_scaler(checkpoint, model, scaler)

    if version_record is not None:
        record_target = str(version_record.metadata.get("model_target_schema", "")).strip().upper()
        record_format = int(version_record.metadata.get("model_format_version", -1))
        if record_target != MODEL_TARGET_SCHEMA or record_format != MODEL_FORMAT_VERSION:
            raise MemoryIntegrityError("Model registry metadata does not match the autonomous checkpoint.")

    resolved_checkpoint = dict(checkpoint)
    resolved_checkpoint["loaded_from"] = str(selected_path)
    resolved_checkpoint["scaler_embedded"] = True
    resolved_checkpoint["feature_names"] = list(feature_names)
    resolved_checkpoint["feature_order"] = list(feature_names)
    resolved_checkpoint["feature_schema_hash"] = checkpoint_schema_hash
    resolved_checkpoint["model_format_version"] = MODEL_FORMAT_VERSION

    if version_record is not None:
        resolved_checkpoint["version_record"] = version_record.to_dict()
        resolved_checkpoint["model_version_id"] = version_record.version_id
        resolved_checkpoint["model_version_status"] = version_record.status
    return model, scaler, resolved_checkpoint


# ============================================================================
# VERSION LIFECYCLE HELPERS
# ============================================================================

def validate_artifact_version(artifact_type: str, version_id: str, **kwargs: Any) -> Any:
    return _version_registry().validate_version(artifact_type, version_id, **kwargs)


def approve_artifact_version(artifact_type: str, version_id: str, **kwargs: Any) -> Any:
    normalized_type = str(artifact_type).strip().lower()
    if normalized_type == "model":
        identity = kwargs.pop("identity", None)
        if identity is None:
            raise MemoryValidationError("Model approval requires the complete TradingBot identity.")
        validation_metadata = kwargs.pop("validation_metadata", None)
        reason = kwargs.pop("reason", "Model passed its explicit evaluation gate.")
        if kwargs:
            raise TypeError("Unsupported model approval arguments: " + ", ".join(sorted(kwargs)))
        return approve_model_version(
            version_id,
            identity=identity,
            validation_metadata=validation_metadata,
            reason=reason,
        )
    return _version_registry().approve_version(artifact_type, version_id, **kwargs)


def deprecate_artifact_version(artifact_type: str, version_id: str, **kwargs: Any) -> Any:
    return _version_registry().deprecate_version(artifact_type, version_id, **kwargs)


def approve_model_version(
    version_id: str,
    *,
    identity: ClientIdentity,
    validation_metadata: Optional[Mapping[str, Any]] = None,
    reason: str = "Model passed its explicit held-out autonomous evaluation gate.",
) -> Any:
    """Approve only an autonomous model with independently verified TEST evidence."""
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    if not isinstance(validation_metadata, Mapping):
        raise MemoryValidationError("Model approval requires explicit evaluation metadata.")
    if validation_metadata.get("passed") is not True or validation_metadata.get("evaluation_passed") is not True:
        raise MemoryValidationError("Model approval is blocked because evaluation did not explicitly pass.")
    if str(validation_metadata.get("evaluated_split", "")).strip().lower() != "test":
        raise MemoryValidationError("Autonomous model approval requires the held-out TEST split.")
    if str(validation_metadata.get("model_target_schema", "")).strip().upper() != MODEL_TARGET_SCHEMA:
        raise MemoryValidationError("Evaluation evidence does not use the autonomous target schema.")

    evaluation_id = str(validation_metadata.get("evaluation_version_id", "")).strip()
    evaluation_hash = str(validation_metadata.get("evaluation_artifact_sha256", "")).strip().lower()
    supplied_model_hash = str(validation_metadata.get("model_artifact_sha256", "")).strip().lower()
    sha_pattern = re.compile(r"^[0-9a-f]{64}$")
    if not evaluation_id or not sha_pattern.fullmatch(evaluation_hash) or not sha_pattern.fullmatch(supplied_model_hash):
        raise MemoryValidationError("Approval metadata must include an evaluation ID and valid artifact SHA-256 hashes.")

    metrics = validation_metadata.get("metrics")
    if not isinstance(metrics, Mapping):
        raise MemoryValidationError("Approval metadata is missing the autonomous evaluation metrics.")
    action_metrics = metrics.get("action")
    price_metrics = metrics.get("price_levels")
    trade_metrics = metrics.get("trade_performance")
    if not isinstance(action_metrics, Mapping) or not isinstance(price_metrics, Mapping) or not isinstance(trade_metrics, Mapping):
        raise MemoryValidationError("Approval requires action, price-level and trade-performance metrics.")
    if trade_metrics.get("available") is not True or trade_metrics.get("scope_verified") is not True:
        raise MemoryValidationError("Approval requires an independently verified historical execution backtest.")
    if str(trade_metrics.get("value_unit", "")).upper() != "R_MULTIPLE":
        raise MemoryValidationError("Approval requires trade results expressed in R multiples.")
    try:
        trade_count = int(trade_metrics.get("trade_count", 0))
        profit_factor = float(trade_metrics.get("profit_factor"))
        expectancy_r = float(trade_metrics.get("expectancy_r"))
        drawdown_r = float(trade_metrics.get("maximum_drawdown_r"))
    except (TypeError, ValueError, OverflowError) as error:
        raise MemoryValidationError("Trade-performance approval metrics are incomplete or invalid.") from error
    if trade_count <= 0 or not all(math.isfinite(value) for value in (profit_factor, expectancy_r, drawdown_r)):
        raise MemoryValidationError("Trade-performance approval metrics must be finite and include at least one trade.")

    try:
        evaluation_module_name = f"{__package__}.evaluation" if __package__ else "engine.evaluation"
        evaluation_module = importlib.import_module(evaluation_module_name)
        report_loader = getattr(evaluation_module, "_load_evaluation_report", None)
        if not callable(report_loader):
            raise MemoryValidationError("The evaluation report verifier is unavailable.")
        stored_report, evaluation_artifact = report_loader(evaluation_id, identity=identity)
    except MemoryErrorBase:
        raise
    except Exception as error:
        raise MemoryIntegrityError("The persisted held-out evaluation report could not be verified.") from error

    if str(evaluation_artifact.get("sha256", "")).strip().lower() != evaluation_hash:
        raise MemoryIntegrityError("Evaluation report hash does not match the approval evidence.")
    if str(stored_report.get("evaluation_id", "")) != evaluation_id:
        raise MemoryIntegrityError("Evaluation report ID does not match the approval evidence.")
    if str(stored_report.get("model_version_id", "")) != str(version_id):
        raise MemoryIntegrityError("Evaluation report references a different model version.")
    if str(stored_report.get("model_artifact_sha256", "")).strip().lower() != supplied_model_hash:
        raise MemoryIntegrityError("Evaluation report references a different model artifact.")
    stored_gate = stored_report.get("approval_gate")
    if not isinstance(stored_gate, Mapping):
        raise MemoryValidationError("Persisted evaluation report has no approval gate.")
    if stored_gate.get("passed") is not True or stored_gate.get("approval_eligible") is not True:
        raise MemoryValidationError("Persisted evaluation report is not eligible for approval.")
    if str(stored_gate.get("evaluated_split", "")).strip().lower() != "test":
        raise MemoryValidationError("Persisted evaluation report was not evaluated on the held-out TEST split.")
    stored_metrics = stored_report.get("metrics")
    if not isinstance(stored_metrics, Mapping):
        raise MemoryIntegrityError("Persisted evaluation report has invalid metrics.")
    if _canonical_json(stored_metrics) != _canonical_json(metrics):
        raise MemoryIntegrityError("Approval metrics do not match the persisted evaluation report.")

    registry = _version_registry()
    record = registry.get_version("model", version_id, identity=identity)
    target_schema = str(record.metadata.get("model_target_schema", "")).strip().upper()
    try:
        model_format = int(record.metadata.get("model_format_version", -1))
    except (TypeError, ValueError, OverflowError) as error:
        raise MemoryIntegrityError("Model registry format version is invalid.") from error
    if target_schema != MODEL_TARGET_SCHEMA or model_format != MODEL_FORMAT_VERSION:
        raise MemoryValidationError("Only the current autonomous model format can be approved.")

    verification = registry.verify_artifact("model", version_id, identity=identity)
    if not verification.get("valid", False):
        raise MemoryIntegrityError("Model artifact failed integrity verification before approval.")
    if str(verification.get("sha256", "")).lower() != supplied_model_hash:
        raise MemoryIntegrityError("Evaluation evidence references a different model checkpoint hash.")

    if record.status == "DRAFT":
        registry.validate_version(
            "model",
            version_id,
            identity=identity,
            validation_metadata=dict(validation_metadata),
        )
    elif record.status not in {"VALIDATED", "APPROVED"}:
        raise MemoryVersionError(f"A model in status {record.status} cannot be approved.")
    return registry.approve_version("model", version_id, identity=identity, reason=reason)


def list_model_versions(*, identity: ClientIdentity, status: Optional[str] = None) -> List[Dict[str, Any]]:
    return [
        record.to_dict()
        for record in _version_registry().list_versions("model", identity=identity, status=status)
    ]


def latest_approved_model_version(*, identity: ClientIdentity) -> Optional[Dict[str, Any]]:
    record = _version_registry().latest_approved("model", identity=identity)
    return record.to_dict() if record is not None else None


def verify_model_version(version_id: str, *, identity: ClientIdentity) -> Dict[str, Any]:
    return _version_registry().verify_artifact("model", version_id, identity=identity)


# ============================================================================
# PUBLIC EXPORTS
# ============================================================================

__all__ = [
    "STORAGE_SCHEMA_VERSION",
    "SOURCE_FINGERPRINT_SCHEMA_VERSION",
    "MODEL_CHECKPOINT_SCHEMA_VERSION",
    "INFERENCE_METADATA_VERSION",
    "MODEL_FORMAT_VERSION",
    "MODEL_TARGET_SCHEMA",
    "BUNDLE_STORAGE_DIRECTORY",
    "DATASET_STORAGE_DIRECTORY",
    "SCALER_STORAGE_DIRECTORY",
    "MemoryErrorBase",
    "MemoryValidationError",
    "MemoryIntegrityError",
    "MemoryVersionError",
    "FeatureScaler",
    "model_dir",
    "model_path",
    "training_bundle_path",
    "fit_scaler",
    "apply_scaler",
    "fit_training_dataset_scaler",
    "apply_training_dataset_scaler",
    "save_training_data_bundle",
    "load_training_data_bundle",
    "load_reusable_training_data_bundle",
    "list_training_data_bundles",
    "delete_training_data_bundle",
    "prepare_and_store_training_data",
    "save_training_dataset",
    "load_training_dataset",
    "list_dataset_versions",
    "save_scaler_artifact",
    "load_scaler_artifact",
    "save_model",
    "load_model",
    "validate_artifact_version",
    "approve_artifact_version",
    "deprecate_artifact_version",
    "approve_model_version",
    "list_model_versions",
    "latest_approved_model_version",
    "verify_model_version",
]
