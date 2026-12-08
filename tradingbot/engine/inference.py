"""Point-in-time-safe inference for autonomous Spectline trading models."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

# ============================================================================
# ENGINE DEPENDENCIES
# ============================================================================

try:
    from . import data as data_engine
    from . import features as features_engine
    from . import history as history_engine
    from . import memory as memory_engine
    from . import model as model_engine
    from . import scaling as scaling_engine
    from . import settings as settings_engine
    from . import storage as storage_engine
except ImportError:
    try:
        from engine import data as data_engine
        from engine import features as features_engine
        from engine import history as history_engine
        from engine import memory as memory_engine
        from engine import model as model_engine
        from engine import scaling as scaling_engine
        from engine import settings as settings_engine
        from engine import storage as storage_engine
    except ImportError:
        data_engine = None
        features_engine = None
        history_engine = None
        memory_engine = None
        model_engine = None
        scaling_engine = None
        settings_engine = None
        storage_engine = None

try:
    from client import ClientIdentity, normalize_market, resolve_identity
except ImportError:
    try:
        from ..client import ClientIdentity, normalize_market, resolve_identity
    except ImportError:
        ClientIdentity = Any

        def normalize_market(value: Any) -> str:
            normalized = str(value).strip().upper().replace("/", "_").replace("\\", "_")
            if not normalized:
                raise ValueError("market cannot be empty.")
            return normalized

        def resolve_identity(
            market: str,
            user_id: Optional[str] = None,
            strategy_id: Optional[str] = None,
            tradingbot_id: Optional[str] = None,
        ) -> Any:
            if memory_engine is None:
                raise ImportError("The TradingBot identity resolver is unavailable.")
            return memory_engine._resolve_memory_identity(
                market,
                user_id=user_id,
                strategy_id=strategy_id,
                tradingbot_id=tradingbot_id,
            )


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

INFERENCE_SCHEMA_VERSION = 2
MODEL_TARGET_SCHEMA = getattr(
    settings_engine,
    "MODEL_TARGET_SCHEMA",
    getattr(model_engine, "MODEL_TARGET_SCHEMA", "AUTONOMOUS_ACTION_ENTRY_SL_TP_V1"),
)
DATASET_TARGET = MODEL_TARGET_SCHEMA
DEFAULT_CLASSIFICATION_THRESHOLD = float(
    getattr(settings_engine, "DEFAULT_ACTION_CONFIDENCE_THRESHOLD", 0.50)
)
DEFAULT_ACTION_CONFIDENCE_THRESHOLD = DEFAULT_CLASSIFICATION_THRESHOLD
DEFAULT_PERSIST_PREDICTIONS = False
MAX_FUTURE_PREDICTION_SKEW_SECONDS = 5
_IDENTITY_FIELDS = ("user_id", "market", "strategy_id", "tradingbot_id")


# ============================================================================
# ERRORS
# ============================================================================

class InferenceError(RuntimeError):
    """Base exception for autonomous inference operations."""


class InferenceValidationError(InferenceError, ValueError):
    """Raised when inference inputs violate the market-data contract."""


class InferenceDependencyError(InferenceError, ImportError):
    """Raised when a required engine dependency is unavailable."""


class InferenceModelError(InferenceError):
    """Raised when a model checkpoint or embedded scaler is invalid."""


class InferenceChronologyError(InferenceError):
    """Raised when an inference request violates point-in-time chronology."""


class InferencePersistenceError(InferenceError):
    """Raised when a requested prediction cannot be persisted."""


# ============================================================================
# NORMALIZATION HELPERS
# ============================================================================

def _required_modules() -> None:
    required = (
        ("engine.data", data_engine),
        ("engine.features", features_engine),
        ("engine.history", history_engine),
        ("engine.memory", memory_engine),
        ("engine.model", model_engine),
        ("engine.scaling", scaling_engine),
        ("engine.settings", settings_engine),
    )
    missing = [name for name, module in required if module is None]
    if missing:
        raise InferenceDependencyError(
            "Required inference modules are unavailable: " + ", ".join(missing)
        )


def _finite_float(value: Any, field_name: str) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _parse_timestamp(value: Any) -> Optional[int]:
    if data_engine is not None:
        parser = getattr(data_engine, "parse_timestamp", None)
        if callable(parser):
            try:
                return parser(value)
            except Exception:
                return None

    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = _finite_float(value, "timestamp")
        if number is None:
            return None
        if abs(number) >= 100_000_000_000:
            number /= 1000.0
        return int(number)
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        return int(parsed.astimezone(timezone.utc).timestamp())
    except (OverflowError, OSError, ValueError):
        return None


def _identity_payload(identity: Any) -> Dict[str, str]:
    if identity is None:
        raise InferenceValidationError("A complete TradingBot identity is required.")
    if callable(getattr(identity, "as_dict", None)):
        raw = identity.as_dict()
    elif isinstance(identity, Mapping):
        raw = dict(identity)
    else:
        raw = {name: getattr(identity, name, None) for name in _IDENTITY_FIELDS}

    result: Dict[str, str] = {}
    for name in _IDENTITY_FIELDS:
        value = raw.get(name)
        if value is None or not str(value).strip():
            raise InferenceValidationError(f"TradingBot identity is missing {name}.")
        normalized = str(value).strip()
        if name == "market":
            normalized = normalize_market(normalized)
        result[name] = normalized
    return result


def _resolve_identity(
    market: str,
    identity: Any = None,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> Any:
    _required_modules()
    normalized_market = normalize_market(market)
    resolver = getattr(memory_engine, "_resolve_memory_identity", None)
    if callable(resolver):
        return resolver(
            normalized_market,
            identity=identity,
            user_id=user_id,
            strategy_id=strategy_id,
            tradingbot_id=tradingbot_id,
        )
    if callable(resolve_identity):
        if identity is not None:
            values = _identity_payload(identity)
            return resolve_identity(
                market=normalized_market,
                user_id=values["user_id"],
                strategy_id=values["strategy_id"],
                tradingbot_id=values["tradingbot_id"],
            )
        return resolve_identity(
            market=normalized_market,
            user_id=user_id,
            strategy_id=strategy_id,
            tradingbot_id=tradingbot_id,
        )
    raise InferenceDependencyError("No TradingBot identity resolver is available.")


def _feature_schema_hash(feature_names: Sequence[str]) -> str:
    payload = "\n".join(str(item) for item in feature_names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _supported_timeframes() -> Tuple[str, ...]:
    return tuple(str(item).strip().upper() for item in settings_engine.SUPPORTED_TIMEFRAMES)


def _normalize_candle_map(
    candles_by_timeframe: Mapping[str, Sequence[Any]],
) -> Tuple[Dict[str, list[Any]], Dict[str, Dict[str, int]]]:
    """Normalize all supplied candle archives and preserve configured frame order."""
    if not isinstance(candles_by_timeframe, Mapping):
        raise InferenceValidationError("candles_by_timeframe must be a timeframe mapping.")

    supported = set(_supported_timeframes())
    raw_by_frame: Dict[str, Sequence[Any]] = {}
    for raw_timeframe, rows in candles_by_timeframe.items():
        timeframe = str(raw_timeframe).strip().upper()
        if timeframe not in supported:
            raise InferenceValidationError(f"Unsupported inference timeframe: {timeframe!r}.")
        if timeframe in raw_by_frame:
            raise InferenceValidationError(
                f"More than one candle archive resolves to timeframe {timeframe}."
            )
        if rows is None:
            raw_by_frame[timeframe] = []
        elif isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
            raise InferenceValidationError(f"Candles for {timeframe} must be a sequence.")
        else:
            raw_by_frame[timeframe] = rows

    normalized: Dict[str, list[Any]] = {}
    reports: Dict[str, Dict[str, int]] = {}
    normalizer = getattr(data_engine, "normalize_candles", None)
    if not callable(normalizer):
        raise InferenceDependencyError("engine.data.normalize_candles() is unavailable.")

    for timeframe in _supported_timeframes():
        rows = raw_by_frame.get(timeframe, [])
        try:
            candles, report = normalizer(rows)
        except Exception as error:
            raise InferenceValidationError(
                f"Could not normalize {timeframe} historical candles."
            ) from error
        report = dict(report or {})
        invalid_count = int(report.get("invalid_candle_count", 0))
        if invalid_count:
            raise InferenceValidationError(
                f"{timeframe} contains {invalid_count} invalid candle record(s)."
            )
        normalized[timeframe] = list(candles)
        reports[timeframe] = {
            "invalid_candle_count": invalid_count,
            "duplicate_candle_count": int(report.get("duplicate_candle_count", 0)),
        }
    return normalized, reports


def _bundle_candles(data_bundle: Mapping[str, Any]) -> Mapping[str, Sequence[Any]]:
    historical = data_bundle.get("historical_data", {})
    if not isinstance(historical, Mapping):
        raise InferenceValidationError("data_bundle.historical_data must be a mapping.")
    candles = historical.get("candles_by_timeframe")
    if not isinstance(candles, Mapping):
        raise InferenceValidationError(
            "data_bundle.historical_data.candles_by_timeframe must be a mapping."
        )
    return candles


def _validate_data_bundle(
    data_bundle: Mapping[str, Any],
    identity: Any,
    market: str,
) -> None:
    if not isinstance(data_bundle, Mapping):
        raise InferenceValidationError("data_bundle must be a mapping.")
    bundle_identity = data_bundle.get("identity")
    if bundle_identity is not None and _identity_payload(bundle_identity) != _identity_payload(identity):
        raise PermissionError("Data bundle identity does not match the requested TradingBot.")
    bundle_market = str(data_bundle.get("market", market)).strip().upper().replace("/", "_").replace("\\", "_")
    if bundle_market != market:
        raise InferenceValidationError("Data bundle market does not match the requested market.")


def _load_market_candles(
    market: str,
    identity: Any,
    *,
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
    data_bundle: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, list[Any]], Dict[str, Dict[str, int]]]:
    if candles_by_timeframe is not None and data_bundle is not None:
        raise InferenceValidationError(
            "Supply candles_by_timeframe or data_bundle, not both."
        )

    if data_bundle is not None:
        _validate_data_bundle(data_bundle, identity, market)
        source = _bundle_candles(data_bundle)
    elif candles_by_timeframe is not None:
        source = candles_by_timeframe
    else:
        loader = getattr(history_engine, "load_candles_with_reports", None)
        if callable(loader):
            try:
                loaded = loader(market, list(_supported_timeframes()), identity=identity)
            except Exception as error:
                raise InferenceValidationError("Could not load market candle archives.") from error
            if not isinstance(loaded, tuple) or len(loaded) != 2:
                raise InferenceDependencyError(
                    "history.load_candles_with_reports() returned an invalid result."
                )
            source = loaded[0]
        else:
            loader = getattr(history_engine, "load_candles_for_timeframes", None)
            if not callable(loader):
                raise InferenceDependencyError("engine.history has no supported candle loader.")
            try:
                source = loader(market, list(_supported_timeframes()), identity=identity)
            except Exception as error:
                raise InferenceValidationError("Could not load market candle archives.") from error
    return _normalize_candle_map(source)


# ============================================================================
# MODEL LOADING AND CONTRACT VALIDATION
# ============================================================================

def _checkpoint_metadata(checkpoint: Mapping[str, Any]) -> Dict[str, Any]:
    summary = checkpoint.get("training_summary", {})
    inference_metadata = checkpoint.get("inference_metadata", {})
    summary = summary if isinstance(summary, Mapping) else {}
    inference_metadata = inference_metadata if isinstance(inference_metadata, Mapping) else {}
    approval = checkpoint.get("approval", {})
    approval = dict(approval) if isinstance(approval, Mapping) else {}

    feature_names = tuple(
        str(item)
        for item in (
            checkpoint.get("feature_names")
            or inference_metadata.get("feature_names")
            or summary.get("feature_names")
            or ()
        )
    )
    schema_hash = str(
        checkpoint.get("feature_schema_hash")
        or inference_metadata.get("feature_schema_hash")
        or summary.get("feature_schema_hash")
        or ""
    ).strip().lower()

    return {
        "identity": dict(checkpoint.get("identity", {})) if isinstance(checkpoint.get("identity"), Mapping) else {},
        "market": str(checkpoint.get("market", "")).strip().upper(),
        "model_version_id": str(checkpoint.get("model_version_id", "")),
        "dataset_version_id": checkpoint.get("dataset_version_id") or summary.get("dataset_version_id"),
        "scaler_version_id": checkpoint.get("scaler_version_id") or summary.get("scaler_version_id"),
        "model_target_schema": str(checkpoint.get("model_target_schema", "")).strip().upper(),
        "model_format_version": checkpoint.get("model_format_version", checkpoint.get("format_version")),
        "feature_names": feature_names,
        "feature_schema_hash": schema_hash,
        "input_size": int(checkpoint.get("input_size", 0) or 0),
        "trained_at": checkpoint.get("trained_at") or summary.get("trained_at"),
        "action_confidence_threshold": checkpoint.get(
            "action_confidence_threshold",
            inference_metadata.get("action_confidence_threshold", summary.get("action_confidence_threshold", DEFAULT_ACTION_CONFIDENCE_THRESHOLD)),
        ),
        "calibration_status": str(summary.get("calibration_status", "NOT_CALIBRATED")).upper(),
        "approval": approval,
        "version_record": checkpoint.get("version_record"),
        "model_version_status": checkpoint.get("model_version_status"),
        "loaded_from": checkpoint.get("loaded_from"),
        "training_summary": dict(summary),
        "inference_metadata": dict(inference_metadata),
    }


def _validate_loaded_model_contract(
    model: Any,
    scaler: Any,
    checkpoint: Mapping[str, Any],
    identity_data: Mapping[str, str],
) -> Dict[str, Any]:
    if not isinstance(checkpoint, Mapping):
        raise InferenceModelError("Model checkpoint is not a mapping.")
    metadata = _checkpoint_metadata(checkpoint)

    if metadata["identity"] != dict(identity_data):
        raise InferenceModelError("Model checkpoint identity does not match the requested TradingBot.")
    if metadata["market"] != identity_data["market"]:
        raise InferenceModelError("Model checkpoint MARKET does not match the requested market.")
    if metadata["model_target_schema"] != str(MODEL_TARGET_SCHEMA).upper():
        raise InferenceModelError("Model checkpoint does not use the autonomous target schema.")
    if int(metadata["model_format_version"] or -1) != int(settings_engine.MODEL_FORMAT_VERSION):
        raise InferenceModelError("Model checkpoint uses an incompatible model format version.")
    if not isinstance(model, model_engine.TradingMicroModel):
        raise InferenceModelError("Loaded checkpoint does not contain TradingMicroModel.")

    expected_names = tuple(str(item) for item in features_engine.MARKET_STATE_FEATURE_NAMES)
    feature_names = metadata["feature_names"]
    if feature_names != expected_names:
        raise InferenceModelError(
            "The current market feature order does not match the feature order embedded in the model."
        )
    calculated_hash = _feature_schema_hash(feature_names)
    if metadata["feature_schema_hash"] != calculated_hash:
        raise InferenceModelError("Model feature schema hash does not match its ordered feature names.")
    if metadata["input_size"] != len(feature_names) or int(model.input_size) != len(feature_names):
        raise InferenceModelError("Model input width does not match its feature schema.")

    scaler_names = tuple(str(item) for item in getattr(scaler, "feature_names", ()) or ())
    if scaler_names != feature_names:
        raise InferenceModelError("Embedded scaler feature order does not match the model.")
    if int(getattr(scaler, "feature_count", -1)) != len(feature_names):
        raise InferenceModelError("Embedded scaler width does not match the model.")
    if str(getattr(scaler, "fit_scope", "")).strip().upper() != "TRAIN_SPLIT_ONLY":
        raise InferenceModelError("Embedded scaler was not fitted exclusively on TRAIN rows.")
    if int(getattr(scaler, "fit_sample_count", 0)) <= 0:
        raise InferenceModelError("Embedded scaler has no valid TRAIN sample count.")
    if str(getattr(scaler, "feature_schema_hash", "")).strip().lower() != calculated_hash:
        raise InferenceModelError("Scaler feature schema hash does not match the model.")

    timeframe_order = tuple(str(item).strip().upper() for item in getattr(scaler, "timeframe_order", ()))
    if timeframe_order != _supported_timeframes():
        raise InferenceModelError("Scaler timeframe order does not match the runtime feature contract.")
    if str(getattr(scaler, "feature_dtype", "")).strip().lower() != "float32":
        raise InferenceModelError("Embedded scaler feature dtype must be float32.")

    mean = np.asarray(getattr(scaler, "mean", []), dtype=np.float64).reshape(-1)
    std = np.asarray(getattr(scaler, "std", []), dtype=np.float64).reshape(-1)
    if (
        mean.size != len(feature_names)
        or std.size != len(feature_names)
        or not np.all(np.isfinite(mean))
        or not np.all(np.isfinite(std))
        or np.any(std <= 0.0)
    ):
        raise InferenceModelError("Embedded scaler statistics are invalid.")

    metadata["feature_count"] = len(feature_names)
    metadata["feature_schema_hash"] = calculated_hash
    metadata["action_classes"] = list(getattr(model, "action_classes", ()))
    metadata["price_target_fields"] = list(getattr(model, "price_target_fields", ()))
    metadata["price_target_units"] = str(getattr(model, "price_target_units", ""))
    metadata["price_parameterization"] = str(getattr(model, "price_parameterization", ""))
    return metadata


def load_approved_model(
    market: str,
    *,
    identity: Any,
    model_version_id: Optional[str] = None,
    model_filename: Optional[str] = None,
    require_approved: bool = True,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load one exact autonomous model and its embedded scaler from memory storage.

    ``model_filename`` is intended for the TESTING model picker. Production
    inference should keep ``require_approved=True``. Draft models can be loaded
    explicitly for offline validation by passing ``require_approved=False``.
    """
    _required_modules()
    if model_version_id is not None and model_filename is not None:
        raise InferenceValidationError("Specify model_version_id or model_filename, not both.")

    resolved = _resolve_identity(market, identity=identity)
    identity_data = _identity_payload(resolved)
    loader = getattr(memory_engine, "load_model", None)
    if not callable(loader):
        raise InferenceDependencyError("engine.memory.load_model() is unavailable.")

    try:
        model, scaler, checkpoint = loader(
            identity_data["market"],
            identity=resolved,
            version_id=model_version_id,
            model_filename=model_filename,
            require_approved=bool(require_approved),
        )
    except Exception as error:
        raise InferenceModelError("Could not load the requested autonomous model checkpoint.") from error

    metadata = _validate_loaded_model_contract(model, scaler, checkpoint, identity_data)
    approval_status = str(metadata.get("approval", {}).get("status", "")).upper()
    registry_status = str(metadata.get("model_version_status") or "").upper()
    if require_approved and registry_status != "APPROVED":
        raise InferenceModelError("The selected model is not registered as APPROVED.")
    if require_approved and approval_status != "APPROVED":
        raise InferenceModelError("The selected checkpoint has no APPROVED certificate.")

    model.eval()
    metadata["approved"] = registry_status == "APPROVED" and approval_status == "APPROVED"
    metadata["approval_status"] = approval_status or registry_status or "DRAFT"
    metadata["model_filename"] = Path(str(metadata.get("loaded_from") or model_filename or "")).name or model_filename
    metadata["checkpoint"] = dict(checkpoint)
    return model, scaler, metadata


# ============================================================================
# POINT-IN-TIME FEATURE CONSTRUCTION
# ============================================================================

def _cut_candles_at(
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    decision_time: int,
) -> Tuple[Dict[str, list[Any]], Dict[str, Any]]:
    """Exclude every candle that was not fully closed by the decision time."""
    cutter = getattr(data_engine, "candles_available_at", None)
    if not callable(cutter):
        raise InferenceDependencyError("engine.data.candles_available_at() is unavailable.")

    closed: Dict[str, list[Any]] = {}
    metadata: Dict[str, Any] = {
        "decision_time": int(decision_time),
        "timeframe_order": list(_supported_timeframes()),
        "timeframes": {},
        "future_candles_excluded": 0,
    }
    for timeframe in _supported_timeframes():
        all_candles = list(candles_by_timeframe.get(timeframe, []))
        try:
            visible = list(cutter(all_candles, timeframe, decision_time, max_count=None))
        except Exception as error:
            raise InferenceChronologyError(
                f"Could not apply the point-in-time cutoff to {timeframe}."
            ) from error
        if len(visible) > len(all_candles):
            raise InferenceChronologyError("Point-in-time candle filtering returned an invalid row count.")

        latest_close_time = None
        if visible:
            latest = visible[-1]
            candle_open = _parse_timestamp(getattr(latest, "time", None))
            if candle_open is None and isinstance(latest, Mapping):
                candle_open = _parse_timestamp(latest.get("time", latest.get("timestamp")))
            duration = int(settings_engine.TIMEFRAME_SECONDS[timeframe])
            latest_close_time = candle_open + duration if candle_open is not None else None
            if latest_close_time is None or latest_close_time > decision_time:
                raise InferenceChronologyError(
                    f"The {timeframe} feature set contains a candle that was not closed at decision time."
                )
        excluded = len(all_candles) - len(visible)
        metadata["future_candles_excluded"] += excluded
        metadata["timeframes"][timeframe] = {
            "available": bool(visible),
            "closed_candle_count": len(visible),
            "latest_closed_candle_close_time": latest_close_time,
            "excluded_future_candle_count": excluded,
        }
        closed[timeframe] = visible
    return closed, metadata


def build_market_feature_row(
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    target_time: Any,
    *,
    market: Optional[str] = None,
    identity: Any = None,
) -> Dict[str, Any]:
    """Build the fixed-width market-only feature row using candles closed by T."""
    _required_modules()
    decision_timestamp = _parse_timestamp(target_time)
    if decision_timestamp is None:
        raise InferenceValidationError("target_time must be a valid UTC timestamp.")
    now = int(time.time())
    if decision_timestamp > now + MAX_FUTURE_PREDICTION_SKEW_SECONDS:
        raise InferenceChronologyError("target_time cannot be materially later than current UTC time.")

    normalized_frames, candle_reports = _normalize_candle_map(candles_by_timeframe)
    visible_frames, point_in_time_metadata = _cut_candles_at(normalized_frames, decision_timestamp)
    if not any(visible_frames.values()):
        raise InferenceValidationError(
            "No fully closed historical candles are available at the requested decision time."
        )

    try:
        feature_vector = np.asarray(
            features_engine.market_state_at(visible_frames, decision_timestamp),
            dtype=np.float32,
        ).reshape(-1)
        feature_metadata = features_engine.market_state_metadata_at(
            visible_frames,
            decision_timestamp,
        )
        reference_price = features_engine.current_price_at(
            visible_frames,
            decision_timestamp,
        )
        atr_value = features_engine.atr_at(visible_frames, decision_timestamp)
    except Exception as error:
        raise InferenceValidationError("Could not build point-in-time market features.") from error

    feature_names = tuple(str(item) for item in features_engine.MARKET_STATE_FEATURE_NAMES)
    expected_size = int(features_engine.MARKET_STATE_FEATURE_SIZE)
    if feature_vector.shape != (expected_size,) or feature_vector.size != len(feature_names):
        raise InferenceModelError(
            f"Market feature vector has width {feature_vector.size}; expected {expected_size}."
        )
    if not np.all(np.isfinite(feature_vector)):
        raise InferenceValidationError("Market feature vector contains NaN or infinite values.")

    reference_value = _finite_float(reference_price, "reference_price")
    atr = _finite_float(atr_value, "atr")
    if reference_value is None or reference_value <= 0.0:
        raise InferenceValidationError("A positive last-closed market price is required for autonomous inference.")
    if atr is None or atr <= 0.0:
        raise InferenceValidationError("A positive ATR value is required for autonomous inference.")

    latest_closed_by_timeframe = {
        timeframe: values.get("latest_closed_candle_close_time")
        for timeframe, values in point_in_time_metadata["timeframes"].items()
    }
    for timeframe, close_time in latest_closed_by_timeframe.items():
        if close_time is not None and int(close_time) > decision_timestamp:
            raise InferenceChronologyError(
                f"The {timeframe} feature metadata references a future candle."
            )

    identity_data = _identity_payload(identity) if identity is not None else None
    normalized_market = normalize_market(market) if market is not None else (
        identity_data["market"] if identity_data else None
    )
    if identity_data is not None and normalized_market != identity_data["market"]:
        raise InferenceValidationError("Feature market does not match the supplied TradingBot identity.")

    schema_hash = _feature_schema_hash(feature_names)
    return {
        "market": normalized_market,
        "identity": identity_data,
        "decision_time": decision_timestamp,
        "feature_as_of_time": decision_timestamp,
        "features": feature_vector,
        "feature_names": feature_names,
        "feature_schema_hash": schema_hash,
        "reference_price": float(reference_value),
        "atr": float(atr),
        "feature_metadata": {
            "schema_kind": "MARKET_ONLY_POINT_IN_TIME",
            "schema_version": int(getattr(features_engine, "MARKET_FEATURE_SCHEMA_VERSION", 1)),
            "feature_count": int(feature_vector.size),
            "feature_schema_hash": schema_hash,
            "timeframe_order": list(_supported_timeframes()),
            "latest_closed_candle_close_time_by_timeframe": latest_closed_by_timeframe,
            "timeframes": point_in_time_metadata["timeframes"],
            "future_candles_excluded": int(point_in_time_metadata["future_candles_excluded"]),
            "candle_quality": candle_reports,
            "price_source": "LAST_CLOSED_CANDLE",
            "atr_source": "POINT_IN_TIME_ATR",
        },
    }


def _decision_time_from_setup_record(setup_record: Mapping[str, Any]) -> Optional[int]:
    for field_name in (
        "decision_time",
        "predicted_at",
        "entry_time",
        "entry_candle_time",
        "time",
        "timestamp",
    ):
        timestamp = _parse_timestamp(setup_record.get(field_name))
        if timestamp is not None:
            return timestamp
    return None


def build_setup_feature_row(
    setup_id: Any,
    data_bundle: Mapping[str, Any],
    *,
    identity: Any,
) -> Dict[str, Any]:
    """Compatibility wrapper that builds market-only features at a setup time.

    The saved setup is used only to resolve its historical decision timestamp.
    Its direction, ENTRY, SL and TP are never passed to the autonomous model.
    """
    _required_modules()
    setup_identifier = str(setup_id).strip()
    if not setup_identifier:
        raise InferenceValidationError("setup_id cannot be empty.")
    identity_data = _identity_payload(identity)
    _validate_data_bundle(data_bundle, identity, identity_data["market"])
    records = data_bundle.get("setup_input_records", {})
    setup_record = records.get(setup_identifier) if isinstance(records, Mapping) else None
    if not isinstance(setup_record, Mapping):
        raise InferenceValidationError(
            f"Setup {setup_identifier!r} was not found in the supplied data bundle."
        )
    decision_time = _decision_time_from_setup_record(setup_record)
    if decision_time is None:
        raise InferenceChronologyError("Setup has no valid timestamp for feature construction.")
    feature_record = build_market_feature_row(
        _bundle_candles(data_bundle),
        decision_time,
        market=identity_data["market"],
        identity=identity,
    )
    return {
        **feature_record,
        "setup_id": setup_identifier,
        "trade_id": str(setup_record.get("trade_id") or setup_identifier),
        "entry_time": _parse_timestamp(setup_record.get("entry_time", setup_record.get("entry_candle_time"))),
        "known_pattern_count": None,
        "known_event_count": None,
        "source_bundle_schema_version": data_bundle.get("schema_version"),
        "source_bundle_created_at": data_bundle.get("created_at"),
    }


def build_setup_feature_row_from_context(
    setup_record: Mapping[str, Any],
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    *,
    market: str,
    identity: Any,
    point_in_time_candles_by_setup: Optional[Mapping[str, Any]] = None,
    market_memory_by_setup: Optional[Mapping[str, Any]] = None,
    relevance_by_setup: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compatibility wrapper using a setup timestamp and market-only features."""
    if not isinstance(setup_record, Mapping):
        raise InferenceValidationError("setup_record must be a mapping.")
    decision_time = _decision_time_from_setup_record(setup_record)
    if decision_time is None:
        raise InferenceChronologyError("Setup record has no decision timestamp.")
    feature_record = build_market_feature_row(
        candles_by_timeframe,
        decision_time,
        market=market,
        identity=identity,
    )
    setup_id = setup_record.get("setup_id", setup_record.get("id"))
    feature_record.update({
        "setup_id": str(setup_id).strip() if setup_id is not None else None,
        "trade_id": str(setup_record.get("trade_id") or setup_id or "") or None,
        "entry_time": _parse_timestamp(setup_record.get("entry_time", setup_record.get("entry_candle_time"))),
        "known_pattern_count": None,
        "known_event_count": None,
        "legacy_setup_context_ignored": True,
    })
    return feature_record


# ============================================================================
# PREDICTION EXECUTION
# ============================================================================

def _check_prediction_chronology(
    decision_time: int,
    prediction_time: int,
) -> None:
    if prediction_time < decision_time:
        raise InferenceChronologyError(
            "Prediction time cannot precede the market-data decision time."
        )
    if prediction_time > int(time.time()) + MAX_FUTURE_PREDICTION_SKEW_SECONDS:
        raise InferenceChronologyError(
            "prediction_time cannot be materially later than current UTC time."
        )


def _persist_market_prediction(
    identity: Any,
    result: Mapping[str, Any],
) -> Dict[str, Any]:
    writer = getattr(storage_engine, "append_timeline_event", None)
    if not callable(writer):
        storage_class = getattr(storage_engine, "HistoricalStorage", None)
        storage = storage_class() if callable(storage_class) else storage_engine
        writer = getattr(storage, "append_timeline_event", None)
    if not callable(writer):
        raise InferencePersistenceError(
            "The current engine.storage module does not expose append_timeline_event(); "
            "the prediction was not persisted."
        )

    event_identity = {
        "identity": result["identity"],
        "market": result["market"],
        "decision_time": result["decision_time"],
        "model_version_id": result.get("model_version_id"),
        "action": result.get("action"),
        "feature_schema_hash": result["feature_schema_hash"],
    }
    event_id = "autonomous_prediction_" + _canonical_hash(event_identity)[:32]
    event = {
        "event_id": event_id,
        "event_type": "AUTONOMOUS_MARKET_DECISION",
        "event_time": int(result["decision_time"]),
        "available_at": int(result["predicted_at"]),
        "market": result["market"],
        "model_version_id": result.get("model_version_id"),
        "dataset_version_id": result.get("dataset_version_id"),
        "scaler_version_id": result.get("scaler_version_id"),
        "action": result.get("action"),
        "predicted_action": result.get("predicted_action"),
        "confidence": result.get("confidence"),
        "action_probabilities": result.get("action_probabilities"),
        "entry": result.get("entry"),
        "stop_loss": result.get("stop_loss"),
        "take_profit": result.get("take_profit"),
        "reference_price": result.get("reference_price"),
        "atr": result.get("atr"),
        "feature_as_of_time": result.get("feature_as_of_time"),
        "feature_schema_hash": result.get("feature_schema_hash"),
    }
    try:
        write_result = writer(identity, event)
    except Exception as error:
        raise InferencePersistenceError("The autonomous prediction could not be appended to storage.") from error
    return {
        "requested": True,
        "persisted": True,
        "event_id": event_id,
        "record_id": getattr(write_result, "record_id", event_id),
        "checksum": getattr(write_result, "checksum", None),
        "path": str(getattr(write_result, "path", "")) or None,
    }


def predict_feature_row(
    market: str,
    features: Any,
    feature_names: Sequence[str],
    *,
    identity: Any,
    decision_time: Any,
    reference_price: Optional[float] = None,
    atr: Optional[float] = None,
    setup_id: Optional[Any] = None,
    trade_id: Optional[Any] = None,
    entry_time: Any = None,
    feature_schema_hash: Optional[str] = None,
    model_version_id: Optional[str] = None,
    model_filename: Optional[str] = None,
    prediction_time: Any = None,
    threshold: Optional[float] = None,
    confidence_threshold: Optional[float] = None,
    require_approved: bool = True,
    persist: bool = DEFAULT_PERSIST_PREDICTIONS,
) -> Dict[str, Any]:
    """Run autonomous inference on one already-built market-only feature row."""
    _required_modules()
    resolved = _resolve_identity(market, identity=identity)
    identity_data = _identity_payload(resolved)
    decision_timestamp = _parse_timestamp(decision_time)
    prediction_timestamp = _parse_timestamp(prediction_time) if prediction_time is not None else int(time.time())
    if decision_timestamp is None or prediction_timestamp is None:
        raise InferenceValidationError("decision_time and prediction_time must be valid UTC timestamps.")
    _check_prediction_chronology(decision_timestamp, prediction_timestamp)

    names = tuple(str(item).strip() for item in feature_names)
    if not names or any(not item for item in names) or len(set(names)) != len(names):
        raise InferenceValidationError("feature_names must be a unique, non-empty ordered sequence.")
    calculated_hash = _feature_schema_hash(names)
    if feature_schema_hash is not None and str(feature_schema_hash).strip().lower() != calculated_hash:
        raise InferenceValidationError("Supplied feature_schema_hash does not match feature_names.")
    if names != tuple(str(item) for item in features_engine.MARKET_STATE_FEATURE_NAMES):
        raise InferenceModelError("Supplied features do not use the current market-only feature schema.")

    try:
        feature_matrix = np.asarray(features, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise InferenceValidationError("Inference features must be numeric.") from error
    if feature_matrix.ndim == 2 and feature_matrix.shape[0] == 1:
        feature_matrix = feature_matrix.reshape(-1)
    if feature_matrix.ndim != 1 or feature_matrix.size != len(names):
        raise InferenceValidationError(
            f"Inference feature row must contain exactly {len(names)} ordered values."
        )
    if not np.all(np.isfinite(feature_matrix)):
        raise InferenceValidationError("Inference feature row contains NaN or infinite values.")

    reference_value = _finite_float(reference_price, "reference_price")
    atr_value = _finite_float(atr, "atr")
    if reference_value is not None and reference_value <= 0.0:
        raise InferenceValidationError("reference_price must be positive.")
    if atr_value is not None and atr_value <= 0.0:
        raise InferenceValidationError("atr must be positive.")

    model, scaler, metadata = load_approved_model(
        identity_data["market"],
        identity=resolved,
        model_version_id=model_version_id,
        model_filename=model_filename,
        require_approved=require_approved,
    )
    if names != tuple(metadata["feature_names"]) or calculated_hash != metadata["feature_schema_hash"]:
        raise InferenceModelError("Inference feature order or schema hash does not match the selected model.")

    if threshold is not None and confidence_threshold is not None:
        if not math.isclose(float(threshold), float(confidence_threshold), rel_tol=0.0, abs_tol=1e-12):
            raise InferenceValidationError("threshold and confidence_threshold cannot disagree.")
    selected_threshold = confidence_threshold if confidence_threshold is not None else threshold
    if selected_threshold is None:
        selected_threshold = metadata.get("action_confidence_threshold", DEFAULT_ACTION_CONFIDENCE_THRESHOLD)
    selected_threshold = _finite_float(selected_threshold, "confidence_threshold")
    if selected_threshold is None or not 0.0 <= selected_threshold <= 1.0:
        raise InferenceValidationError("confidence_threshold must be between 0 and 1.")

    try:
        prediction = model_engine.predict_from_features(
            model,
            scaler,
            feature_matrix,
            feature_names=names,
            confidence_threshold=float(selected_threshold),
            reference_price=reference_value,
            atr=atr_value,
        )
    except Exception as error:
        raise InferenceModelError("The selected autonomous model rejected the feature row.") from error

    action = str(prediction.get("action", "")).strip().upper()
    predicted_action = str(prediction.get("predicted_action", action)).strip().upper()
    if action not in {"WAIT", "BUY", "SELL"} or predicted_action not in {"WAIT", "BUY", "SELL"}:
        raise InferenceModelError("The model returned an unsupported action.")
    confidence = _finite_float(prediction.get("confidence"), "confidence")
    if confidence is None or not 0.0 <= confidence <= 1.0:
        raise InferenceModelError("The model returned an invalid confidence value.")
    action_probabilities = prediction.get("action_probabilities")
    if not isinstance(action_probabilities, Mapping):
        raise InferenceModelError("The model did not return action probabilities.")
    normalized_probabilities: Dict[str, float] = {}
    for action_name in ("WAIT", "BUY", "SELL"):
        value = _finite_float(action_probabilities.get(action_name), f"{action_name}_probability")
        if value is None or not 0.0 <= value <= 1.0:
            raise InferenceModelError("The model returned malformed action probabilities.")
        normalized_probabilities[action_name] = value
    if not math.isclose(sum(normalized_probabilities.values()), 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise InferenceModelError("The model action probabilities do not sum to one.")

    if action in {"BUY", "SELL"}:
        entry = _finite_float(prediction.get("entry"), "entry")
        stop_loss = _finite_float(prediction.get("stop_loss"), "stop_loss")
        take_profit = _finite_float(prediction.get("take_profit"), "take_profit")
        if entry is None or stop_loss is None or take_profit is None:
            raise InferenceModelError(
                "The model signalled a trade but absolute ENTRY, SL and TP prices could not be produced."
            )
        if min(entry, stop_loss, take_profit) <= 0.0:
            raise InferenceModelError("Predicted trade prices must be positive.")
        if action == "BUY" and not stop_loss < entry < take_profit:
            raise InferenceModelError("Predicted BUY levels do not satisfy SL < ENTRY < TP.")
        if action == "SELL" and not take_profit < entry < stop_loss:
            raise InferenceModelError("Predicted SELL levels do not satisfy TP < ENTRY < SL.")
    else:
        entry = stop_loss = take_profit = None

    outcome_probability = _finite_float(
        prediction.get("tp_before_sl_probability"),
        "tp_before_sl_probability",
    )
    if outcome_probability is None or not 0.0 <= outcome_probability <= 1.0:
        raise InferenceModelError("The model returned an invalid auxiliary TP/SL probability.")

    setup_identifier = str(setup_id).strip() if setup_id is not None else None
    trade_identifier = str(trade_id).strip() if trade_id is not None else setup_identifier
    entry_timestamp = _parse_timestamp(entry_time) if entry_time is not None else None

    result: Dict[str, Any] = {
        "inference_schema_version": INFERENCE_SCHEMA_VERSION,
        "status": "NO_TRADE" if action == "WAIT" else "TRADE_PROPOSAL",
        "market": identity_data["market"],
        "identity": identity_data,
        "action": action,
        "predicted_action": predicted_action,
        "action_index": int(settings_engine.ACTION_TO_INDEX[action]),
        "predicted_action_index": int(prediction.get("action_index", settings_engine.ACTION_TO_INDEX[predicted_action])),
        "side": "LONG" if action == "BUY" else "SHORT" if action == "SELL" else None,
        "direction": "LONG" if action == "BUY" else "SHORT" if action == "SELL" else None,
        "confidence": confidence,
        "confidence_threshold": float(selected_threshold),
        "action_probabilities": normalized_probabilities,
        "entry": entry,
        "entry_price": entry,
        "stop_loss": stop_loss,
        "stop_loss_price": stop_loss,
        "sl": stop_loss,
        "take_profit": take_profit,
        "take_profit_price": take_profit,
        "tp": take_profit,
        "price_target_units": prediction.get("price_target_units"),
        "price_parameterization": prediction.get("price_parameterization"),
        "entry_offset_atr": prediction.get("entry_offset_atr"),
        "stop_loss_distance_atr": prediction.get("stop_loss_distance_atr"),
        "take_profit_distance_atr": prediction.get("take_profit_distance_atr"),
        "reference_price": reference_value,
        "atr": atr_value,
        "tp_before_sl_probability": outcome_probability,
        "probability": outcome_probability,
        "predicted_outcome": prediction.get("predicted_outcome"),
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "model_format_version": int(settings_engine.MODEL_FORMAT_VERSION),
        "calibration_status": metadata.get("calibration_status", "NOT_CALIBRATED"),
        "is_calibrated": str(metadata.get("calibration_status", "NOT_CALIBRATED")).upper() == "CALIBRATED",
        "model_version_id": metadata.get("model_version_id"),
        "model_filename": metadata.get("model_filename"),
        "dataset_version_id": metadata.get("dataset_version_id"),
        "scaler_version_id": metadata.get("scaler_version_id"),
        "model_approved": bool(metadata.get("approved", False)),
        "decision_time": decision_timestamp,
        "feature_as_of_time": decision_timestamp,
        "predicted_at": prediction_timestamp,
        "prediction_role": "AUTONOMOUS_MARKET_DECISION",
        "setup_id": setup_identifier,
        "trade_id": trade_identifier,
        "entry_time": entry_timestamp,
        "feature_schema_hash": calculated_hash,
        "feature_count": len(names),
        "persistence": {"requested": bool(persist), "persisted": False},
    }

    if persist:
        result["persistence"] = _persist_market_prediction(resolved, result)
    return result


def predict_market(
    market: str,
    target_time: Any = None,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Any = None,
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
    data_bundle: Optional[Mapping[str, Any]] = None,
    model_version_id: Optional[str] = None,
    model_filename: Optional[str] = None,
    prediction_time: Any = None,
    confidence_threshold: Optional[float] = None,
    threshold: Optional[float] = None,
    require_approved: bool = True,
    persist: bool = DEFAULT_PERSIST_PREDICTIONS,
) -> Dict[str, Any]:
    """Predict WAIT/BUY/SELL directly from the market without a setup_id."""
    _required_modules()
    normalized_market = normalize_market(market)
    resolved = _resolve_identity(
        normalized_market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    identity_data = _identity_payload(resolved)
    decision_timestamp = _parse_timestamp(target_time) if target_time is not None else int(time.time())
    if decision_timestamp is None:
        raise InferenceValidationError("target_time must be a valid UTC timestamp.")

    candles, _ = _load_market_candles(
        normalized_market,
        resolved,
        candles_by_timeframe=candles_by_timeframe,
        data_bundle=data_bundle,
    )
    feature_record = build_market_feature_row(
        candles,
        decision_timestamp,
        market=normalized_market,
        identity=resolved,
    )

    if confidence_threshold is not None and threshold is not None:
        if not math.isclose(float(confidence_threshold), float(threshold), rel_tol=0.0, abs_tol=1e-12):
            raise InferenceValidationError("threshold and confidence_threshold cannot disagree.")
    selected_threshold = confidence_threshold if confidence_threshold is not None else threshold
    result = predict_feature_row(
        normalized_market,
        feature_record["features"],
        feature_record["feature_names"],
        identity=resolved,
        decision_time=decision_timestamp,
        reference_price=feature_record["reference_price"],
        atr=feature_record["atr"],
        feature_schema_hash=feature_record["feature_schema_hash"],
        model_version_id=model_version_id,
        model_filename=model_filename,
        prediction_time=prediction_time,
        threshold=selected_threshold,
        require_approved=require_approved,
        persist=persist,
    )
    result["feature_metadata"] = feature_record["feature_metadata"]
    result["market_candle_reports"] = _normalize_candle_map(candles)[1]
    result["identity"] = identity_data
    return result


def predict_market_from_context(
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    *,
    market: str,
    identity: Any,
    target_time: Any = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Predict autonomously from caller-supplied historical candle archives."""
    return predict_market(
        market,
        target_time,
        identity=identity,
        candles_by_timeframe=candles_by_timeframe,
        **kwargs,
    )


def predict_setup(
    market: str,
    setup_id: Any = None,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Any = None,
    data_bundle: Optional[Mapping[str, Any]] = None,
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
    model_version_id: Optional[str] = None,
    model_filename: Optional[str] = None,
    prediction_time: Any = None,
    threshold: Optional[float] = None,
    confidence_threshold: Optional[float] = None,
    persist: bool = DEFAULT_PERSIST_PREDICTIONS,
    allow_post_entry_analysis: bool = True,
    point_in_time_candle_limit: int = 240,
    require_approved: bool = True,
) -> Dict[str, Any]:
    """Backward-compatible entry point; setup_id is optional and is not a model input."""
    normalized_market = normalize_market(market)
    resolved = _resolve_identity(
        normalized_market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    target_time = _parse_timestamp(prediction_time) if prediction_time is not None else None
    if setup_id is not None and data_bundle is not None:
        _validate_data_bundle(data_bundle, resolved, normalized_market)
        records = data_bundle.get("setup_input_records", {})
        record = records.get(str(setup_id)) if isinstance(records, Mapping) else None
        if isinstance(record, Mapping):
            target_time = _decision_time_from_setup_record(record) or target_time
        if candles_by_timeframe is None:
            candles_by_timeframe = _bundle_candles(data_bundle)
            data_bundle = None
    result = predict_market(
        normalized_market,
        target_time,
        identity=resolved,
        candles_by_timeframe=candles_by_timeframe,
        data_bundle=data_bundle,
        model_version_id=model_version_id,
        model_filename=model_filename,
        prediction_time=prediction_time,
        threshold=threshold,
        confidence_threshold=confidence_threshold,
        require_approved=require_approved,
        persist=persist,
    )
    if setup_id is not None:
        result["setup_id"] = str(setup_id).strip()
        result["legacy_setup_context_ignored"] = True
    result["allow_post_entry_analysis"] = bool(allow_post_entry_analysis)
    return result


def predict_setup_from_context(
    setup_record: Optional[Mapping[str, Any]],
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    *,
    market: str,
    identity: Any,
    point_in_time_candles_by_setup: Optional[Mapping[str, Any]] = None,
    market_memory_by_setup: Optional[Mapping[str, Any]] = None,
    relevance_by_setup: Optional[Mapping[str, Any]] = None,
    model_version_id: Optional[str] = None,
    model_filename: Optional[str] = None,
    prediction_time: Any = None,
    threshold: Optional[float] = None,
    confidence_threshold: Optional[float] = None,
    persist: bool = DEFAULT_PERSIST_PREDICTIONS,
    allow_post_entry_analysis: bool = True,
    require_approved: bool = True,
) -> Dict[str, Any]:
    """Compatibility wrapper that no longer uses supplied setup geometry as input."""
    record = setup_record if isinstance(setup_record, Mapping) else {}
    target_time = _decision_time_from_setup_record(record)
    if target_time is None:
        target_time = _parse_timestamp(prediction_time) if prediction_time is not None else None
    result = predict_market(
        market,
        target_time,
        identity=identity,
        candles_by_timeframe=candles_by_timeframe,
        model_version_id=model_version_id,
        model_filename=model_filename,
        prediction_time=prediction_time,
        threshold=threshold,
        confidence_threshold=confidence_threshold,
        require_approved=require_approved,
        persist=persist,
    )
    setup_id = record.get("setup_id", record.get("id")) if record else None
    if setup_id is not None:
        result["setup_id"] = str(setup_id).strip()
        result["legacy_setup_context_ignored"] = True
    result["allow_post_entry_analysis"] = bool(allow_post_entry_analysis)
    return result


def predict_from_features(
    market: str,
    features: Any,
    feature_names: Sequence[str],
    *,
    identity: Any,
    decision_time: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Public alias for direct market-only feature-row inference."""
    return predict_feature_row(
        market,
        features,
        feature_names,
        identity=identity,
        decision_time=decision_time,
        **kwargs,
    )


def get_inference_model_info(
    market: str,
    *,
    identity: Any,
    model_version_id: Optional[str] = None,
    model_filename: Optional[str] = None,
    require_approved: bool = True,
) -> Dict[str, Any]:
    """Return verified metadata for the exact model used by autonomous inference."""
    resolved = _resolve_identity(market, identity=identity)
    _, scaler, metadata = load_approved_model(
        market,
        identity=resolved,
        model_version_id=model_version_id,
        model_filename=model_filename,
        require_approved=require_approved,
    )
    public = {key: value for key, value in metadata.items() if key != "checkpoint"}
    public.update({
        "scaler_fit_scope": getattr(scaler, "fit_scope", None),
        "scaler_fit_sample_count": int(getattr(scaler, "fit_sample_count", 0)),
        "scaler_method": getattr(scaler, "method", None),
        "scaler_feature_schema_hash": getattr(scaler, "feature_schema_hash", None),
        "scaler_timeframe_order": list(getattr(scaler, "timeframe_order", ())),
    })
    return public


# ============================================================================
# PUBLIC EXPORTS
# ============================================================================

run_inference = predict_market
infer_setup = predict_setup

__all__ = [
    "INFERENCE_SCHEMA_VERSION",
    "MODEL_TARGET_SCHEMA",
    "DATASET_TARGET",
    "DEFAULT_CLASSIFICATION_THRESHOLD",
    "DEFAULT_ACTION_CONFIDENCE_THRESHOLD",
    "InferenceError",
    "InferenceValidationError",
    "InferenceDependencyError",
    "InferenceModelError",
    "InferenceChronologyError",
    "InferencePersistenceError",
    "load_approved_model",
    "build_market_feature_row",
    "build_setup_feature_row",
    "build_setup_feature_row_from_context",
    "predict_feature_row",
    "predict_market",
    "predict_market_from_context",
    "predict_setup",
    "predict_setup_from_context",
    "predict_from_features",
    "run_inference",
    "infer_setup",
    "get_inference_model_info",
]
