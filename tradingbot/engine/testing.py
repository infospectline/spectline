"""Chronological out-of-sample historical testing for Spectline TP-before-SL models."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import gzip
import hashlib
import json
import math
import os
import re
import threading
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:
    torch = None


# ============================================================================
# MODULE DEPENDENCIES
# ============================================================================

try:
    from . import dataset as dataset_engine
    from . import evaluation as evaluation_engine
    from . import memory as memory_engine
    from . import scaling as scaling_engine
    from . import versions as versions_engine
except ImportError:
    try:
        from engine import dataset as dataset_engine
        from engine import evaluation as evaluation_engine
        from engine import memory as memory_engine
        from engine import scaling as scaling_engine
        from engine import versions as versions_engine
    except ImportError:
        dataset_engine = None
        evaluation_engine = None
        memory_engine = None
        scaling_engine = None
        versions_engine = None


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

MODULE_SCHEMA_VERSION = 2
MODEL_TARGET_SCHEMA = "AUTONOMOUS_ACTION_ENTRY_SL_TP_V1"
DATASET_TARGET_NAME = MODEL_TARGET_SCHEMA
TEST_RUN_DIRECTORY = "HISTORICAL_TESTS"
TEST_RUN_LOG_FILENAME = "TEST_RUNS.jsonl"
DEFAULT_CLASSIFICATION_THRESHOLD = 0.50
MODEL_FORMAT_VERSION = 5
ACTION_CLASSES = ("WAIT", "BUY", "SELL")
ACTION_TO_INDEX = {name: index for index, name in enumerate(ACTION_CLASSES)}
INDEX_TO_ACTION = {index: name for name, index in ACTION_TO_INDEX.items()}
PRICE_TARGET_FIELDS = ("entry", "stop_loss", "take_profit")
PRICE_TARGET_UNITS = "ATR_OFFSETS_FROM_LAST_CLOSED_CLOSE"
DEFAULT_CALIBRATION_BINS = 10
DEFAULT_MINIMUM_TEST_SAMPLES = 1
SAFE_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")
PROBABILITY_BUCKETS = (
    (0.0, 0.2),
    (0.2, 0.4),
    (0.4, 0.6),
    (0.6, 0.8),
    (0.8, 1.000000000001),
)

_THREAD_LOCKS: Dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


# ============================================================================
# ERRORS AND DATA TYPES
# ============================================================================

class TestingError(RuntimeError):
    """Base exception for historical model testing failures."""


class TestingValidationError(TestingError, ValueError):
    """Raised when test data or a testing request violates the contract."""


class TestingDependencyError(TestingError, ImportError):
    """Raised when a required engine dependency is unavailable."""


class TestingIntegrityError(TestingError):
    """Raised when a model, dataset or report fails an integrity check."""


class TestingSchemaError(TestingError):
    """Raised when model and dataset schemas are incompatible."""


# ============================================================================
# VALIDATION AND SERIALIZATION HELPERS
# ============================================================================

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generated_id(prefix: str = "historical_test") -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{timestamp}_{uuid.uuid4().hex[:12]}"


def _safe_identifier(value: Any, name: str) -> str:
    normalized = str(value or "").strip()
    if not SAFE_IDENTIFIER_PATTERN.fullmatch(normalized):
        raise TestingValidationError(f"{name} is empty or contains unsupported characters.")
    return normalized


def _finite_float(value: Any, name: str, *, minimum: Optional[float] = None, maximum: Optional[float] = None) -> float:
    if isinstance(value, bool):
        raise TestingValidationError(f"{name} must be a finite number.")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TestingValidationError(f"{name} must be a finite number.") from error
    if not math.isfinite(normalized):
        raise TestingValidationError(f"{name} must be a finite number.")
    if minimum is not None and normalized < minimum:
        raise TestingValidationError(f"{name} must be at least {minimum}.")
    if maximum is not None and normalized > maximum:
        raise TestingValidationError(f"{name} must not exceed {maximum}.")
    return normalized


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return _json_safe(value.to_dict())
        except Exception:
            pass
    return str(value)


def _canonical_json(value: Any) -> bytes:
    try:
        text = json.dumps(
            _json_safe(value),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise TestingValidationError("Testing report is not JSON serializable.") from error
    return text.encode("utf-8")


def _parse_timestamp(value: Any, name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise TestingSchemaError(f"{name} is missing or invalid.")
    if isinstance(value, (int, np.integer)):
        timestamp = int(value)
    elif isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)) or not float(value).is_integer():
            raise TestingSchemaError(f"{name} must be an integer Unix timestamp.")
        timestamp = int(value)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise TestingSchemaError(f"{name} is empty.")
        try:
            numeric = float(raw)
            if not math.isfinite(numeric) or not numeric.is_integer():
                raise ValueError
            timestamp = int(numeric)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError as error:
                raise TestingSchemaError(f"{name} is not a supported timestamp.") from error
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            timestamp = int(parsed.timestamp())
    else:
        raise TestingSchemaError(f"{name} has an unsupported timestamp type.")
    if timestamp < 0:
        raise TestingSchemaError(f"{name} cannot be negative.")
    return timestamp


def _identity_dict(identity: Any) -> Dict[str, str]:
    if identity is None:
        raise TestingValidationError("A complete TradingBot identity is required.")
    if isinstance(identity, Mapping):
        raw = dict(identity)
    else:
        method = getattr(identity, "as_dict", None)
        if not callable(method):
            raise TestingValidationError("identity must be a mapping or expose as_dict().")
        raw = dict(method())
    required = ("user_id", "market", "strategy_id", "tradingbot_id")
    missing = [key for key in required if raw.get(key) is None or not str(raw[key]).strip()]
    if missing:
        raise TestingValidationError("A complete TradingBot identity is required: " + ", ".join(missing))
    normalized = {key: str(raw[key]).strip() for key in required}
    normalized["market"] = normalized["market"].upper().replace("/", "_").replace("\\", "_")
    for key, value in normalized.items():
        if len(value) > 128 or value in {".", ".."} or any(char in value for char in ("/", "\\", "\x00")):
            raise TestingValidationError(f"Identity field {key} contains an unsafe value.")
    return normalized


def _record_dict(record: Any) -> Dict[str, Any]:
    if isinstance(record, Mapping):
        return dict(record)
    method = getattr(record, "to_dict", None)
    if callable(method):
        result = method()
        if isinstance(result, Mapping):
            return dict(result)
    return {}


def _module_dependency(module: Any, name: str) -> Any:
    if module is None:
        raise TestingDependencyError(f"{name} is unavailable.")
    return module


# ============================================================================
# DATASET AND CHRONOLOGY VALIDATION
# ============================================================================

def _normalize_dataset_arrays(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize the autonomous multi-output dataset contract."""
    if not isinstance(dataset, Mapping):
        raise TestingValidationError("dataset must be a mapping.")
    if dataset.get("target") != DATASET_TARGET_NAME:
        raise TestingSchemaError("Dataset target does not use the autonomous ACTION/ENTRY/SL/TP schema.")
    if str(dataset.get("model_target_schema", "")).strip().upper() != MODEL_TARGET_SCHEMA:
        raise TestingSchemaError("Dataset model_target_schema is incompatible with the autonomous model.")

    validator = getattr(dataset_engine, "validate_training_dataset", None) if dataset_engine is not None else None
    if not callable(validator):
        raise TestingDependencyError("The autonomous dataset validator is unavailable.")
    validation = validator(dataset)
    if not isinstance(validation, Mapping) or validation.get("valid") is not True:
        errors = validation.get("errors", []) if isinstance(validation, Mapping) else []
        raise TestingSchemaError("Dataset validation failed: " + "; ".join(str(item) for item in errors))

    try:
        features = np.asarray(dataset.get("features"), dtype=np.float32)
        actions = np.asarray(dataset.get("action_targets", dataset.get("targets")), dtype=np.int64).reshape(-1)
        price_targets = np.asarray(dataset.get("price_targets"), dtype=np.float32)
        raw_prices = np.asarray(dataset.get("price_targets_raw"), dtype=np.float64)
        price_masks = np.asarray(dataset.get("price_target_masks"), dtype=bool)
        sample_weights = np.asarray(dataset.get("sample_weights"), dtype=np.float32).reshape(-1)
        outcome_targets = np.asarray(dataset.get("outcome_targets"), dtype=np.int64).reshape(-1)
        outcome_mask = np.asarray(dataset.get("outcome_mask"), dtype=bool).reshape(-1)
    except (TypeError, ValueError, OverflowError) as error:
        raise TestingValidationError("Autonomous dataset arrays must be numeric.") from error

    sample_count = int(actions.size)
    if features.ndim != 2 or sample_count == 0 or features.shape[0] != sample_count or features.shape[1] == 0:
        raise TestingSchemaError("Autonomous feature and action target dimensions do not align.")
    if price_targets.shape != (sample_count, 3) or raw_prices.shape != (sample_count, 3):
        raise TestingSchemaError("Autonomous price target arrays must have shape (sample_count, 3).")
    if price_masks.shape != (sample_count, 3):
        raise TestingSchemaError("Autonomous price target masks must have shape (sample_count, 3).")
    if sample_weights.shape != (sample_count,):
        raise TestingSchemaError("Autonomous sample weights must align with the target rows.")
    if outcome_targets.shape != (sample_count,) or outcome_mask.shape != (sample_count,):
        raise TestingSchemaError("Autonomous outcome targets and masks must align with the target rows.")
    for name, array in (
        ("features", features),
        ("price_targets", price_targets),
        ("price_targets_raw", raw_prices),
        ("sample_weights", sample_weights),
    ):
        if not np.all(np.isfinite(array)):
            raise TestingValidationError(f"Dataset {name} contains NaN or infinity.")
    if not np.all(np.isin(actions, tuple(ACTION_TO_INDEX.values()))):
        raise TestingSchemaError("Action targets must use WAIT=0, BUY=1 or SELL=2.")
    if not np.all(np.isin(outcome_targets, (-1, 0, 1))):
        raise TestingSchemaError("Outcome targets must use -1=UNKNOWN, 0=SL_FIRST or 1=TP_FIRST.")
    if not np.array_equal(outcome_mask, outcome_targets != -1):
        raise TestingSchemaError("Outcome mask does not match the unknown outcome target values.")
    if np.any(sample_weights <= 0.0) or np.any(sample_weights > 1.0):
        raise TestingSchemaError("Sample weights must be in the interval (0, 1].")

    feature_names = tuple(str(item) for item in dataset.get("feature_names", ()))
    if len(feature_names) != features.shape[1] or len(set(feature_names)) != len(feature_names):
        raise TestingSchemaError("Dataset feature_names do not match the feature matrix width.")
    lowered_names = tuple(name.lower() for name in feature_names)
    forbidden_tokens = (
        "actual_outcome", "outcome_known_at", "exit_time", "exit_price",
        "label_target", "label_id", "label_available_at", "tp_hit", "sl_hit",
    )
    leaked_names = [
        name for name, lowered in zip(feature_names, lowered_names)
        if any(token in lowered for token in forbidden_tokens)
    ]
    if leaked_names:
        raise TestingSchemaError(
            "Feature schema contains outcome or label fields: " + ", ".join(leaked_names[:10])
        )

    feature_schema = dataset.get("feature_schema")
    if not isinstance(feature_schema, Mapping):
        raise TestingSchemaError("Dataset is missing its feature schema metadata.")
    schema_hash = str(feature_schema.get("sha256") or dataset.get("feature_schema_hash") or "").strip().lower()
    if not schema_hash:
        raise TestingSchemaError("Dataset feature schema hash is missing.")
    calculated_hash = hashlib.sha256("\n".join(feature_names).encode("utf-8")).hexdigest()
    if schema_hash != calculated_hash:
        raise TestingSchemaError("Dataset feature schema hash does not match the ordered feature names.")
    if int(feature_schema.get("feature_count", -1)) != features.shape[1]:
        raise TestingSchemaError("Dataset feature_count does not match the feature matrix width.")
    declared_names = tuple(str(item) for item in feature_schema.get("feature_names", feature_names))
    if declared_names != feature_names:
        raise TestingSchemaError("Feature schema order does not match feature_names.")

    target_schema = dataset.get("target_schema")
    if not isinstance(target_schema, Mapping):
        raise TestingSchemaError("Dataset is missing target_schema metadata.")
    if tuple(target_schema.get("action_classes", ())) != ACTION_CLASSES:
        raise TestingSchemaError("Dataset action class order must be WAIT, BUY, SELL.")
    if tuple(target_schema.get("price_fields", ())) != PRICE_TARGET_FIELDS:
        raise TestingSchemaError("Dataset price target order must be ENTRY, STOP LOSS, TAKE PROFIT.")
    if str(target_schema.get("price_units", "")) != PRICE_TARGET_UNITS:
        raise TestingSchemaError("Dataset price target units are incompatible with the model.")

    sample_metadata = dataset.get("sample_metadata")
    label_metadata = dataset.get("label_metadata")
    if not isinstance(sample_metadata, Sequence) or isinstance(sample_metadata, (str, bytes)):
        raise TestingSchemaError("Dataset sample_metadata must be a sequence.")
    if not isinstance(label_metadata, Sequence) or isinstance(label_metadata, (str, bytes)):
        raise TestingSchemaError("Dataset label_metadata must be a sequence.")
    if len(sample_metadata) != sample_count or len(label_metadata) != sample_count:
        raise TestingSchemaError("Dataset metadata rows must align one-to-one with target rows.")

    normalized_samples: List[Dict[str, Any]] = []
    normalized_labels: List[Dict[str, Any]] = []
    for index, (sample_raw, label_raw) in enumerate(zip(sample_metadata, label_metadata)):
        if not isinstance(sample_raw, Mapping) or not isinstance(label_raw, Mapping):
            raise TestingSchemaError(f"Dataset metadata row {index} must contain mappings.")
        sample = dict(sample_raw)
        label = dict(label_raw)
        decision_time = _parse_timestamp(sample.get("decision_time"), f"sample_metadata[{index}].decision_time")
        feature_cutoff = _parse_timestamp(sample.get("feature_cutoff_time"), f"sample_metadata[{index}].feature_cutoff_time")
        label_decision = _parse_timestamp(label.get("decision_time"), f"label_metadata[{index}].decision_time")
        label_available = _parse_timestamp(sample.get("label_available_at"), f"sample_metadata[{index}].label_available_at")
        if decision_time != feature_cutoff or decision_time != label_decision:
            raise TestingSchemaError(f"Metadata row {index} does not align its decision and feature cutoff times.")
        if label_available < decision_time:
            raise TestingSchemaError(f"Metadata row {index} has a label available before its decision time.")
        close_map = sample.get("latest_closed_candle_close_time_by_timeframe", {})
        if isinstance(close_map, Mapping):
            for timeframe, close_time in close_map.items():
                if close_time is None:
                    continue
                parsed_close = _parse_timestamp(close_time, f"sample_metadata[{index}].{timeframe}_close_time")
                if parsed_close > decision_time:
                    raise TestingSchemaError(
                        f"Future {timeframe} candle is present in the features at decision time {decision_time}."
                    )
        sample["decision_time"] = decision_time
        sample["feature_cutoff_time"] = feature_cutoff
        sample["label_available_at"] = label_available
        normalized_samples.append(sample)
        normalized_labels.append(label)

    splits = dataset.get("splits")
    if not isinstance(splits, Mapping):
        raise TestingSchemaError("Dataset is missing chronological split metadata.")
    normalized_splits: Dict[str, List[int]] = {}
    all_seen: set[int] = set()
    for name in ("train_indices", "validation_indices", "test_indices"):
        values = splits.get(name, [])
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise TestingSchemaError(f"splits.{name} must be a sequence.")
        selected: List[int] = []
        for raw_index in values:
            if isinstance(raw_index, bool):
                raise TestingSchemaError(f"splits.{name} contains an invalid index.")
            try:
                index = int(raw_index)
            except (TypeError, ValueError, OverflowError) as error:
                raise TestingSchemaError(f"splits.{name} contains an invalid index.") from error
            if index < 0 or index >= sample_count or index != raw_index:
                raise TestingSchemaError(f"splits.{name} contains an out-of-range or non-integer index.")
            if index in all_seen:
                raise TestingSchemaError("Chronological dataset splits overlap.")
            all_seen.add(index)
            selected.append(index)
        times = [normalized_samples[index]["decision_time"] for index in selected]
        if times != sorted(times):
            raise TestingSchemaError(f"The {name} split is not stored in chronological order.")
        normalized_splits[name] = selected

    for split_name in ("train", "validation", "test"):
        if not normalized_splits[f"{split_name}_indices"]:
            raise TestingSchemaError(f"A formal historical test requires a non-empty {split_name} split.")

    for index, action in enumerate(actions.tolist()):
        if action == ACTION_TO_INDEX["WAIT"]:
            if np.any(price_masks[index]) or np.any(np.abs(price_targets[index]) > 1e-8):
                raise TestingSchemaError(f"WAIT sample {index} must not contain price targets.")
        elif not np.all(price_masks[index]):
            raise TestingSchemaError(f"BUY/SELL sample {index} must contain ENTRY, SL and TP targets.")

    dataset_id = str(dataset.get("dataset_id", "")).strip()
    if not dataset_id:
        raise TestingSchemaError("Dataset is missing its immutable dataset_id.")

    return {
        "features": features,
        "actions": actions,
        "price_targets": price_targets,
        "raw_prices": raw_prices,
        "price_masks": price_masks,
        "sample_weights": sample_weights,
        "outcomes": outcome_targets,
        "outcome_mask": outcome_mask,
        "feature_names": feature_names,
        "feature_schema": dict(feature_schema),
        "feature_schema_hash": schema_hash,
        "sample_metadata": normalized_samples,
        "label_metadata": normalized_labels,
        "splits": normalized_splits,
        "dataset_id": dataset_id,
        "identity": _extract_dataset_identity(dataset),
        "raw_splits": dict(splits),
    }


def _validate_point_in_time_rows(data: Mapping[str, Any], indices: Sequence[int]) -> List[Dict[str, int]]:
    rows: List[Dict[str, int]] = []
    for index in indices:
        sample = data["sample_metadata"][int(index)]
        decision_time = _parse_timestamp(sample.get("decision_time"), f"sample_metadata[{index}].decision_time")
        cutoff_time = _parse_timestamp(sample.get("feature_cutoff_time"), f"sample_metadata[{index}].feature_cutoff_time")
        available_time = _parse_timestamp(sample.get("label_available_at"), f"sample_metadata[{index}].label_available_at")
        if decision_time != cutoff_time:
            raise TestingSchemaError(f"Test sample {index} contains a feature cutoff after or before its decision time.")
        if available_time < decision_time:
            raise TestingSchemaError(f"Test sample {index} has an invalid label availability time.")
        rows.append({
            "index": int(index),
            "decision_time": decision_time,
            "label_available_at": available_time,
        })
    return rows


def _validate_chronological_purge(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify point-in-time features and purged chronological split boundaries."""
    split_rows: Dict[str, List[Dict[str, int]]] = {}
    for split_name in ("train", "validation", "test"):
        indices = data["splits"][f"{split_name}_indices"]
        split_rows[split_name] = _validate_point_in_time_rows(data, indices)
        ordered = sorted(split_rows[split_name], key=lambda item: (item["decision_time"], item["index"]))
        if ordered != split_rows[split_name]:
            raise TestingSchemaError(f"The {split_name} split is not stored in chronological decision-time order.")

    train_rows = split_rows["train"]
    validation_rows = split_rows["validation"]
    test_rows = split_rows["test"]
    validation_start = min(row["decision_time"] for row in validation_rows)
    test_start = min(row["decision_time"] for row in test_rows)
    train_max_decision = max(row["decision_time"] for row in train_rows)
    validation_max_decision = max(row["decision_time"] for row in validation_rows)
    train_max_known = max(row["label_available_at"] for row in train_rows)
    validation_max_known = max(row["label_available_at"] for row in validation_rows)

    if train_max_decision >= validation_start:
        raise TestingSchemaError("Training decisions do not precede validation decisions.")
    if validation_max_decision >= test_start:
        raise TestingSchemaError("Validation decisions do not precede test decisions.")
    if train_max_known >= validation_start:
        raise TestingSchemaError("Training labels were not fully known before validation began.")
    if validation_max_known >= test_start:
        raise TestingSchemaError("Validation labels were not fully known before testing began.")

    test_rows_sorted = sorted(test_rows, key=lambda item: (item["decision_time"], item["index"]))
    return {
        "mode": str((data.get("raw_splits") or {}).get("mode", "CHRONOLOGICAL_PURGED")),
        "train_count": len(train_rows),
        "validation_count": len(validation_rows),
        "test_count": len(test_rows),
        "train_max_decision_time": train_max_decision,
        "train_max_label_available_at": train_max_known,
        "validation_start_time": validation_start,
        "validation_max_decision_time": validation_max_decision,
        "validation_max_label_available_at": validation_max_known,
        "test_start_time": test_start,
        "test_end_time": max(row["decision_time"] for row in test_rows_sorted),
        "test_rows": test_rows_sorted,
        "purge_verified": True,
        "point_in_time_features_verified": True,
    }


def _extract_dataset_identity(dataset: Mapping[str, Any]) -> Optional[Dict[str, str]]:
    raw = dataset.get("identity")
    if raw is None:
        return None
    return _identity_dict(raw)


# ============================================================================
# MODEL AND SCALER INFERENCE
# ============================================================================

def _validate_scaler_for_dataset(scaler: Any, data: Mapping[str, Any]) -> None:
    if scaling_engine is None:
        raise TestingDependencyError("engine.scaling is unavailable.")
    if getattr(scaler, "fit_scope", None) != "TRAIN_SPLIT_ONLY":
        raise TestingSchemaError("Scaler must be fitted exclusively on the training split.")
    train_indices = data["splits"]["train_indices"]
    if int(getattr(scaler, "fit_sample_count", 0)) != len(train_indices):
        raise TestingSchemaError("Scaler fit sample count does not match the dataset training split.")
    scaler_names = tuple(str(item) for item in (getattr(scaler, "feature_names", ()) or ()))
    if scaler_names != data["feature_names"]:
        raise TestingSchemaError("Dataset feature order does not match the trained scaler.")
    scaler_dataset_id = getattr(scaler, "fit_dataset_id", None)
    if scaler_dataset_id and str(scaler_dataset_id) != str(data["dataset_id"]):
        raise TestingSchemaError("Scaler was fitted on a different immutable dataset.")
    expected_indices_hash = hashlib.sha256(
        json.dumps(train_indices, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    scaler_indices_hash = getattr(scaler, "fit_indices_hash", None)
    if not scaler_indices_hash or str(scaler_indices_hash) != expected_indices_hash:
        raise TestingSchemaError("Scaler fit indices do not match the exact chronological training split.")
    scaler_hash = getattr(scaler, "feature_schema_hash", None)
    if not scaler_hash or str(scaler_hash) != data["feature_schema_hash"]:
        raise TestingSchemaError("Dataset feature schema hash does not match the trained scaler.")
    if int(getattr(scaler, "feature_count", len(data["feature_names"]))) != len(data["feature_names"]):
        raise TestingSchemaError("Scaler feature width does not match the dataset.")


def _predict_autonomous_outputs(
    model: Any,
    scaler: Any,
    dataset: Mapping[str, Any],
    data: Mapping[str, Any],
    indices: Sequence[int],
) -> Dict[str, np.ndarray]:
    if torch is None:
        raise TestingDependencyError("PyTorch is required for autonomous historical testing.")
    _module_dependency(scaling_engine, "engine.scaling")
    if not callable(model):
        raise TestingValidationError("model must be callable.")
    model_schema = str(getattr(model, "model_target_schema", "")).strip().upper()
    if model_schema != MODEL_TARGET_SCHEMA:
        raise TestingSchemaError("Loaded model does not use the autonomous ACTION/ENTRY/SL/TP schema.")
    if int(getattr(model, "architecture_version", -1)) != MODEL_FORMAT_VERSION:
        raise TestingSchemaError("Loaded model architecture version is incompatible.")
    if int(getattr(model, "input_size", 0)) != data["features"].shape[1]:
        raise TestingSchemaError("Model input width does not match the dataset feature width.")

    _validate_scaler_for_dataset(scaler, data)
    selected_indices = np.asarray(indices, dtype=np.int64)
    if selected_indices.ndim != 1 or selected_indices.size == 0:
        raise TestingValidationError("Historical test indices must be a non-empty one-dimensional sequence.")
    if np.any(selected_indices < 0) or np.any(selected_indices >= data["features"].shape[0]):
        raise TestingSchemaError("Historical test indices contain an out-of-range row.")

    scaled = scaling_engine.apply_scaler(
        data["features"][selected_indices],
        scaler,
        feature_names=data["feature_names"],
        feature_schema=data["feature_schema"],
    )
    if not np.all(np.isfinite(scaled)):
        raise TestingSchemaError("Scaled held-out test features contain non-finite values.")

    if evaluation_engine is None:
        raise TestingDependencyError("engine.evaluation is required for autonomous model testing.")
    predictor = getattr(evaluation_engine, "_run_autonomous_model", None)
    if not callable(predictor):
        raise TestingDependencyError("The autonomous evaluation inference helper is unavailable.")
    try:
        outputs = predictor(model, scaled)
    except Exception as error:
        if isinstance(error, TestingError):
            raise
        raise TestingSchemaError("Autonomous model inference failed on the held-out test split.") from error

    required = ("action_probabilities", "price_parameters", "outcome_probabilities")
    if not isinstance(outputs, Mapping) or any(key not in outputs for key in required):
        raise TestingSchemaError("Autonomous model did not return all required output heads.")
    action_probabilities = np.asarray(outputs["action_probabilities"], dtype=np.float64)
    price_parameters = np.asarray(outputs["price_parameters"], dtype=np.float64)
    outcome_probabilities = np.asarray(outputs["outcome_probabilities"], dtype=np.float64).reshape(-1)
    row_count = selected_indices.size
    if action_probabilities.shape != (row_count, 3):
        raise TestingSchemaError("Action probabilities must have shape (test_rows, 3).")
    if price_parameters.shape != (row_count, 3):
        raise TestingSchemaError("Price parameters must have shape (test_rows, 3).")
    if outcome_probabilities.shape != (row_count,):
        raise TestingSchemaError("Outcome probabilities must contain one value per test row.")
    if not all(np.all(np.isfinite(value)) for value in (action_probabilities, price_parameters, outcome_probabilities)):
        raise TestingSchemaError("Model outputs contain NaN or infinity.")
    if np.any(action_probabilities < 0.0) or np.any(action_probabilities > 1.0):
        raise TestingSchemaError("Action probabilities must be in [0, 1].")
    if not np.allclose(np.sum(action_probabilities, axis=1), 1.0, atol=1e-4):
        raise TestingSchemaError("Action probabilities must sum to one per row.")
    if np.any(outcome_probabilities < 0.0) or np.any(outcome_probabilities > 1.0):
        raise TestingSchemaError("Outcome probabilities must be in [0, 1].")
    if np.any(price_parameters[:, 1:] <= 0.0):
        raise TestingSchemaError("Predicted SL and TP distances must be positive.")
    return {
        "action_probabilities": action_probabilities,
        "price_parameters": price_parameters,
        "outcome_probabilities": outcome_probabilities,
        "scaled_features": np.asarray(scaled, dtype=np.float32),
    }


# ============================================================================
# AUTONOMOUS HISTORICAL TEST REPORTS
# ============================================================================

def _predicted_action_indices(probabilities: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    raw_indices = np.argmax(probabilities, axis=1).astype(np.int64)
    confidence = np.max(probabilities, axis=1).astype(np.float64)
    actions = np.where(confidence >= float(threshold), raw_indices, ACTION_TO_INDEX["WAIT"]).astype(np.int64)
    return actions, confidence


def _absolute_price_predictions(
    action: int,
    parameters: Sequence[float],
    sample: Mapping[str, Any],
) -> Dict[str, Optional[float]]:
    if action not in (ACTION_TO_INDEX["BUY"], ACTION_TO_INDEX["SELL"]):
        return {"entry": None, "stop_loss": None, "take_profit": None}
    try:
        reference = float(sample.get("current_price_at_decision"))
        atr = float(sample.get("atr_at_decision"))
        entry_offset, stop_distance, take_distance = [float(item) for item in parameters]
    except (TypeError, ValueError, OverflowError):
        return {"entry": None, "stop_loss": None, "take_profit": None}
    if not all(math.isfinite(value) for value in (reference, atr, entry_offset, stop_distance, take_distance)) or reference <= 0 or atr <= 0 or stop_distance <= 0 or take_distance <= 0:
        return {"entry": None, "stop_loss": None, "take_profit": None}
    entry = reference + entry_offset * atr
    if action == ACTION_TO_INDEX["BUY"]:
        stop = entry - stop_distance * atr
        target = entry + take_distance * atr
        valid = stop < entry < target
    else:
        stop = entry + stop_distance * atr
        target = entry - take_distance * atr
        valid = target < entry < stop
    if not valid or min(entry, stop, target) <= 0.0:
        return {"entry": None, "stop_loss": None, "take_profit": None}
    return {"entry": float(entry), "stop_loss": float(stop), "take_profit": float(target)}


def _build_decision_results(
    data: Mapping[str, Any],
    test_rows: Sequence[Mapping[str, int]],
    outputs: Mapping[str, np.ndarray],
    threshold: float,
) -> List[Dict[str, Any]]:
    probabilities = np.asarray(outputs["action_probabilities"], dtype=np.float64)
    parameters = np.asarray(outputs["price_parameters"], dtype=np.float64)
    outcome_probabilities = np.asarray(outputs["outcome_probabilities"], dtype=np.float64)
    if probabilities.shape[0] != len(test_rows) or parameters.shape[0] != len(test_rows) or outcome_probabilities.size != len(test_rows):
        raise TestingSchemaError("Prediction rows do not align with the held-out test metadata.")
    predicted_actions, confidences = _predicted_action_indices(probabilities, threshold)
    results: List[Dict[str, Any]] = []
    for position, chronology in enumerate(test_rows):
        index = int(chronology["index"])
        sample = data["sample_metadata"][index]
        label = data["label_metadata"][index]
        action_prob = probabilities[position]
        predicted_action = int(predicted_actions[position])
        price_values = parameters[position]
        absolute_prices = _absolute_price_predictions(predicted_action, price_values, sample)
        price_available = absolute_prices["entry"] is not None
        actual_action = int(data["actions"][index])
        actual_price_mask = data["price_masks"][index]
        actual_prices = data["raw_prices"][index]
        actual_price_dict = {
            name: float(actual_prices[column]) if bool(actual_price_mask[column]) else None
            for column, name in enumerate(PRICE_TARGET_FIELDS)
        }
        outcome_index = int(data["outcomes"][index])
        results.append({
            "sequence_index": int(position),
            "dataset_row_index": index,
            "sample_id": str(sample.get("sample_id", label.get("sample_id", ""))),
            "setup_id": str(label.get("setup_id", "")),
            "decision_time": int(chronology["decision_time"]),
            "label_available_at": int(chronology["label_available_at"]),
            "sample_type": str(sample.get("sample_type", "UNKNOWN")),
            "label_quality": str(sample.get("label_quality", "UNKNOWN")),
            "actual_action": INDEX_TO_ACTION[actual_action],
            "predicted_action": INDEX_TO_ACTION[predicted_action],
            "raw_predicted_action": INDEX_TO_ACTION[int(np.argmax(action_prob))],
            "confidence": float(confidences[position]),
            "confidence_threshold": float(threshold),
            "action_probabilities": {
                name: float(action_prob[index_value])
                for name, index_value in ACTION_TO_INDEX.items()
            },
            "price_parameters_atr": {
                "entry_offset_atr": float(price_values[0]),
                "stop_loss_distance_atr": float(price_values[1]),
                "take_profit_distance_atr": float(price_values[2]),
            },
            "predicted_prices": absolute_prices,
            "predicted_price_conversion_available": bool(price_available),
            "actual_prices": actual_price_dict,
            "actual_price_target_mask": {
                name: bool(actual_price_mask[column])
                for column, name in enumerate(PRICE_TARGET_FIELDS)
            },
            "outcome_probability_tp_before_sl": float(outcome_probabilities[position]),
            "predicted_outcome": "TP_FIRST" if outcome_probabilities[position] >= 0.5 else "SL_FIRST",
            "actual_outcome": None if outcome_index < 0 else ("TP_FIRST" if outcome_index == 1 else "SL_FIRST"),
            "outcome_available": bool(data["outcome_mask"][index]),
        })
    return results


def _monthly_summary(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        month = datetime.fromtimestamp(int(row["decision_time"]), tz=timezone.utc).strftime("%Y-%m")
        buckets[month].append(row)
    report: List[Dict[str, Any]] = []
    for month in sorted(buckets):
        values = buckets[month]
        report.append({
            "month": month,
            "sample_count": len(values),
            "action_accuracy": float(np.mean([
                item["predicted_action"] == item["actual_action"] for item in values
            ])),
            "actual_action_counts": {
                action: sum(item["actual_action"] == action for item in values)
                for action in ACTION_CLASSES
            },
            "predicted_action_counts": {
                action: sum(item["predicted_action"] == action for item in values)
                for action in ACTION_CLASSES
            },
            "mean_confidence": float(np.mean([float(item["confidence"]) for item in values])),
        })
    return report


def _probability_bucket_summary(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for lower, upper in PROBABILITY_BUCKETS:
        selected = [row for row in rows if lower <= float(row["confidence"]) < upper]
        result.append({
            "lower_bound": float(lower),
            "upper_bound": float(min(upper, 1.0)),
            "sample_count": len(selected),
            "mean_confidence": float(np.mean([float(item["confidence"]) for item in selected])) if selected else None,
            "action_accuracy": float(np.mean([
                item["predicted_action"] == item["actual_action"] for item in selected
            ])) if selected else None,
        })
    return result


def _prediction_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "decision_count": len(rows),
        "predicted_action_counts": {
            action: sum(row.get("predicted_action") == action for row in rows)
            for action in ACTION_CLASSES
        },
        "actual_action_counts": {
            action: sum(row.get("actual_action") == action for row in rows)
            for action in ACTION_CLASSES
        },
        "price_conversion_available_count": sum(bool(row.get("predicted_price_conversion_available")) for row in rows),
        "realized_trade_count": 0,
        "note": "Predicted decisions are not treated as executed trades; realized performance requires an independent candle-level simulator.",
    }


def _baseline_metrics(training_targets: np.ndarray, test_targets: np.ndarray) -> Dict[str, Any]:
    if training_targets.size == 0 or test_targets.size == 0:
        return {"status": "UNAVAILABLE", "reason": "Training or test action targets are empty."}
    counts = np.bincount(np.asarray(training_targets, dtype=np.int64), minlength=3)
    majority_index = int(np.argmax(counts))
    prediction = np.full(test_targets.shape[0], majority_index, dtype=np.int64)
    return {
        "status": "AVAILABLE",
        "baseline": "TRAINING_SET_MAJORITY_ACTION",
        "training_action_counts": {name: int(counts[index]) for name, index in ACTION_TO_INDEX.items()},
        "majority_action": INDEX_TO_ACTION[majority_index],
        "test_accuracy": float(np.mean(prediction == test_targets)),
    }


def _validate_external_trade_results(
    trade_results: Any,
    *,
    model_version_id: Optional[str],
    identity: Optional[Mapping[str, str]],
    dataset_id: str,
    test_rows: Sequence[Mapping[str, int]],
) -> Optional[Dict[str, Any]]:
    if trade_results is None:
        return None
    if not isinstance(trade_results, Mapping):
        raise TestingValidationError("trade_results must be a mapping with verified backtest metadata and a trades list.")
    payload = dict(trade_results)
    trades = payload.get("trades")
    if not isinstance(trades, Sequence) or isinstance(trades, (str, bytes)) or not trades:
        raise TestingValidationError("trade_results.trades must be a non-empty sequence.")
    if str(payload.get("split", "")).strip().lower() != "test":
        raise TestingValidationError("Trade backtest results must belong exclusively to the held-out test split.")
    if str(payload.get("dataset_id", "")) != str(dataset_id):
        raise TestingValidationError("Trade backtest dataset_id does not match the tested dataset.")
    if model_version_id is not None and str(payload.get("model_version_id", "")) != str(model_version_id):
        raise TestingValidationError("Trade backtest model_version_id does not match the tested model.")
    if identity is not None:
        try:
            external_identity = _identity_dict(payload.get("identity"))
        except TestingValidationError as error:
            raise TestingValidationError("Trade backtest results must identify the tested TradingBot.") from error
        if external_identity != dict(identity):
            raise TestingValidationError("Trade backtest identity does not match the tested TradingBot.")
    required_flags = (
        "backtest_complete", "chronological_order", "transaction_costs_included", "no_lookahead_verified"
    )
    missing = [name for name in required_flags if payload.get(name) is not True]
    if missing:
        raise TestingValidationError("Trade backtest is missing required verification flags: " + ", ".join(missing))
    test_start = min(int(row["decision_time"]) for row in test_rows)
    test_end = max(int(row["decision_time"]) for row in test_rows)
    decision_times: List[int] = []
    for index, trade in enumerate(trades):
        if not isinstance(trade, Mapping):
            raise TestingValidationError(f"trade_results.trades[{index}] must be a mapping.")
        decision_time = _parse_timestamp(trade.get("decision_time"), f"trade_results.trades[{index}].decision_time")
        if decision_time < test_start or decision_time > test_end:
            raise TestingValidationError("Trade backtest contains a decision outside the held-out test period.")
        if trade.get("model_version_id") is not None and model_version_id is not None and str(trade.get("model_version_id")) != str(model_version_id):
            raise TestingValidationError(f"Trade backtest trade {index} belongs to a different model version.")
        decision_times.append(decision_time)
    if decision_times != sorted(decision_times):
        raise TestingValidationError("Trade backtest trades are not in chronological decision-time order.")
    return payload


def _absolute_price_metrics(
    data: Mapping[str, Any],
    indices: Sequence[int],
    outputs: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    errors: Dict[str, List[float]] = {name: [] for name in PRICE_TARGET_FIELDS}
    valid_samples = 0
    for position, dataset_index in enumerate(indices):
        action = int(data["actions"][int(dataset_index)])
        mask = data["price_masks"][int(dataset_index)]
        if action not in (ACTION_TO_INDEX["BUY"], ACTION_TO_INDEX["SELL"]) or not np.all(mask):
            continue
        sample = data["sample_metadata"][int(dataset_index)]
        predicted = _absolute_price_predictions(action, outputs["price_parameters"][position], sample)
        if predicted["entry"] is None:
            continue
        actual = data["raw_prices"][int(dataset_index)]
        valid_samples += 1
        for column, name in enumerate(PRICE_TARGET_FIELDS):
            errors[name].append(abs(float(predicted[name]) - float(actual[column])))
    return {
        "target_units": "ABSOLUTE_MARKET_PRICE",
        "valid_sample_count": int(valid_samples),
        "parameter_metrics": {
            name: {
                "sample_count": len(values),
                "mae_price_units": float(np.mean(values)) if values else None,
            }
            for name, values in errors.items()
        },
        "note": "Absolute price errors are measured against manually labelled trade levels and are not realized execution results.",
    }


def run_historical_test(
    model: Any,
    scaler: Any,
    dataset: Mapping[str, Any],
    *,
    model_version_id: Optional[str] = None,
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
    calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    minimum_test_samples: int = DEFAULT_MINIMUM_TEST_SAMPLES,
    identity: Optional[Any] = None,
    run_id: Optional[str] = None,
    persist: bool = False,
    trade_results: Any = None,
) -> Dict[str, Any]:
    """Run frozen autonomous predictions on the untouched chronological test split."""
    if evaluation_engine is None or scaling_engine is None:
        raise TestingDependencyError("engine.evaluation and engine.scaling are required.")
    if torch is None:
        raise TestingDependencyError("PyTorch is required for autonomous historical testing.")
    threshold_value = _finite_float(threshold, "threshold", minimum=0.0, maximum=1.0)
    if threshold_value in (0.0, 1.0):
        raise TestingValidationError("threshold must be strictly between 0 and 1.")
    if isinstance(calibration_bins, bool) or not isinstance(calibration_bins, (int, np.integer)) or not 2 <= int(calibration_bins) <= 100:
        raise TestingValidationError("calibration_bins must be an integer between 2 and 100.")
    if isinstance(minimum_test_samples, bool) or not isinstance(minimum_test_samples, (int, np.integer)) or int(minimum_test_samples) < 1:
        raise TestingValidationError("minimum_test_samples must be a positive integer.")

    data = _normalize_dataset_arrays(dataset)
    chronology = _validate_chronological_purge(data)
    test_rows = chronology["test_rows"]
    if len(test_rows) < int(minimum_test_samples):
        raise TestingValidationError(
            f"The held-out test split contains {len(test_rows)} rows; {minimum_test_samples} are required."
        )
    test_indices = [int(row["index"]) for row in test_rows]

    supplied_identity = _identity_dict(identity) if identity is not None else data["identity"]
    if supplied_identity is not None and data["identity"] is not None and supplied_identity != data["identity"]:
        raise TestingValidationError("Dataset identity does not match the requested TradingBot identity.")

    outputs = _predict_autonomous_outputs(model, scaler, dataset, data, test_indices)
    test_actions = data["actions"][np.asarray(test_indices, dtype=np.int64)]
    test_prices = data["price_targets"][np.asarray(test_indices, dtype=np.int64)]
    test_masks = data["price_masks"][np.asarray(test_indices, dtype=np.int64)]
    test_outcomes = data["outcomes"][np.asarray(test_indices, dtype=np.int64)]
    test_outcome_mask = data["outcome_mask"][np.asarray(test_indices, dtype=np.int64)]

    verified_trade_results = _validate_external_trade_results(
        trade_results,
        model_version_id=model_version_id,
        identity=supplied_identity,
        dataset_id=data["dataset_id"],
        test_rows=test_rows,
    )
    evaluation_report = evaluation_engine.evaluate_autonomous_predictions(
        test_actions,
        outputs["action_probabilities"],
        test_prices,
        outputs["price_parameters"],
        price_target_masks=test_masks,
        outcome_targets=test_outcomes,
        outcome_mask=test_outcome_mask,
        outcome_probabilities=outputs["outcome_probabilities"],
        threshold=threshold_value,
        calibration_bins=int(calibration_bins),
        split="test",
        trade_results=verified_trade_results,
    )
    metrics = dict(evaluation_report.get("metrics", {}))
    price_metrics = dict(metrics.get("price_levels", {}))
    price_metrics["absolute_price_metrics"] = _absolute_price_metrics(data, test_indices, outputs)
    metrics["price_levels"] = price_metrics

    decision_results = _build_decision_results(data, test_rows, outputs, threshold_value)
    training_indices = np.asarray(data["splits"]["train_indices"], dtype=np.int64)
    test_targets = np.asarray(test_actions, dtype=np.int64)
    baseline = _baseline_metrics(data["actions"][training_indices], test_targets)
    test_time_range = {
        "start": min(row["decision_time"] for row in test_rows),
        "end": max(row["decision_time"] for row in test_rows),
    }
    label_available_range = {
        "start": min(row["label_available_at"] for row in test_rows),
        "end": max(row["label_available_at"] for row in test_rows),
    }
    target_counts = {
        action: int(np.sum(test_actions == index))
        for action, index in ACTION_TO_INDEX.items()
    }
    report: Dict[str, Any] = {
        "schema_version": MODULE_SCHEMA_VERSION,
        "testing_run_id": _safe_identifier(run_id or _generated_id(), "run_id"),
        "created_at": _utc_now(),
        "testing_mode": "FROZEN_AUTONOMOUS_MODEL_CHRONOLOGICAL_FORWARD_TEST",
        "target": DATASET_TARGET_NAME,
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "model_format_version": MODEL_FORMAT_VERSION,
        "action_classes": list(ACTION_CLASSES),
        "price_target_fields": list(PRICE_TARGET_FIELDS),
        "price_target_units": PRICE_TARGET_UNITS,
        "model_version_id": str(model_version_id) if model_version_id else None,
        "dataset_id": data["dataset_id"],
        "identity": supplied_identity,
        "split": "test",
        "confidence_threshold": threshold_value,
        "sample_count": int(len(test_actions)),
        "feature_count": int(data["features"].shape[1]),
        "feature_schema_hash": data["feature_schema_hash"],
        "test_action_counts": target_counts,
        "chronology": {key: value for key, value in chronology.items() if key != "test_rows"},
        "test_decision_time_range": test_time_range,
        "test_label_available_time_range": label_available_range,
        "metrics": metrics,
        "approval_gate": dict(evaluation_report.get("approval_gate", {})),
        "calibration_status": evaluation_report.get("calibration_status", "ASSESSED_NOT_CALIBRATED"),
        "training_majority_baseline": baseline,
        "monthly_summary": _monthly_summary(decision_results),
        "confidence_bucket_summary": _probability_bucket_summary(decision_results),
        "prediction_summary": _prediction_summary(decision_results),
        "decision_results": decision_results,
        "trade_backtest_input": {
            "available": verified_trade_results is not None,
            "trade_count": len(verified_trade_results.get("trades", [])) if verified_trade_results else 0,
            "sha256": hashlib.sha256(_canonical_json(verified_trade_results)).hexdigest() if verified_trade_results else None,
        },
        "integrity": {
            "chronological_purge_verified": True,
            "point_in_time_features_verified": True,
            "features_checked_for_label_field_names": True,
            "scaler_fit_scope": str(getattr(scaler, "fit_scope", "")),
            "scaler_fit_sample_count": int(getattr(scaler, "fit_sample_count", 0)),
            "train_sample_count": len(data["splits"]["train_indices"]),
            "validation_sample_count": len(data["splits"]["validation_indices"]),
            "test_sample_count": len(test_actions),
            "test_rows_excluded_from_scaler_fit": True,
            "test_rows_excluded_from_model_training": True,
            "model_weights_frozen_during_test": True,
            "future_candles_used_as_features": False,
        },
        "limitations": [
            "This report evaluates autonomous action and price predictions on the untouched supervised test split.",
            "Predicted decisions are not counted as executed trades. Realized PnL, spread, slippage, fills and position sizing require an independent candle-level execution simulator.",
            "When supplied, trade-performance results are accepted only with matching model, dataset, identity and held-out test scope plus explicit chronological, transaction-cost and no-lookahead verification flags.",
            "The model is frozen during this test. No retraining, threshold tuning or calibration fitting is performed on the held-out test split.",
        ],
        "approval_performed": False,
        "model_state_changed": False,
    }
    if persist:
        if supplied_identity is None:
            raise TestingValidationError("Persisting a test report requires a complete TradingBot identity.")
        report["persistence"] = _persist_test_report(report, supplied_identity)
    else:
        report["persistence"] = {"persisted": False}
    return report


# ============================================================================
# VERSIONED MODEL TESTING
# ============================================================================

def _load_identity(market: str, identity: Any) -> Any:
    _module_dependency(memory_engine, "engine.memory")
    resolver = getattr(memory_engine, "_resolve_memory_identity", None)
    if not callable(resolver):
        raise TestingDependencyError("engine.memory identity resolver is unavailable.")
    resolved = resolver(market, identity=identity)
    if _identity_dict(resolved) != _identity_dict(identity):
        raise TestingValidationError("Resolved TradingBot identity does not match the supplied identity.")
    return resolved

# ============================================================================
# DIRECT RUNTIME DATASET AND MODEL LOADING
# ============================================================================

def _runtime_root(identity: Any) -> Path:
    """Resolve the exact TradingBot RUNTIME directory."""

    _module_dependency(memory_engine, "engine.memory")

    getter = getattr(memory_engine, "get_runtime_dir", None)

    if not callable(getter):
        raise TestingDependencyError(
            "engine.memory does not expose get_runtime_dir()."
        )

    try:
        return Path(getter(identity)).expanduser().resolve()

    except Exception as error:
        raise TestingDependencyError(
            "TradingBot RUNTIME directory could not be resolved."
        ) from error


def _load_runtime_dataset(
    dataset_id: str,
    *,
    identity: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Load a dataset directly from RUNTIME/AI_PREPARATION/DATASETS.

    No external dataset version registry is required.
    """

    safe_id = _safe_identifier(dataset_id, "dataset_id")

    runtime_root = _runtime_root(identity)

    directory_value = getattr(
        memory_engine,
        "DATASET_STORAGE_DIRECTORY",
        Path("AI_PREPARATION") / "DATASETS",
    )

    suffix = str(
        getattr(
            memory_engine,
            "DEFAULT_DATASET_SUFFIX",
            ".dataset.json.gz",
        )
    )

    dataset_directory = runtime_root / Path(directory_value)

    dataset_path = (
        dataset_directory / f"{safe_id}{suffix}"
    ).resolve()

    try:
        dataset_path.relative_to(dataset_directory.resolve())

    except ValueError as error:
        raise TestingValidationError(
            "Dataset path escapes the TradingBot RUNTIME directory."
        ) from error

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Runtime dataset {safe_id!r} was not found."
        )

    try:

        with gzip.open(
            dataset_path,
            "rt",
            encoding="utf-8",
        ) as handle:
            envelope = json.load(handle)

    except (
        OSError,
        EOFError,
        gzip.BadGzipFile,
        json.JSONDecodeError,
    ) as error:

        raise TestingIntegrityError(
            "Stored RUNTIME dataset is unreadable or corrupted."
        ) from error

    if not isinstance(envelope, Mapping):
        raise TestingIntegrityError(
            "Stored RUNTIME dataset envelope is malformed."
        )

    expected_schema = getattr(
        memory_engine,
        "STORAGE_SCHEMA_VERSION",
        None,
    )

    if envelope.get("storage_schema_version") != expected_schema:
        raise TestingSchemaError(
            "Stored RUNTIME dataset uses an unsupported storage schema."
        )

    if str(envelope.get("dataset_id", "")) != safe_id:
        raise TestingIntegrityError(
            "Dataset identifier does not match its runtime filename."
        )

    expected_identity = _identity_dict(identity)

    if envelope.get("identity") != expected_identity:
        raise PermissionError(
            "Stored RUNTIME dataset belongs to a different TradingBot."
        )

    encoded_dataset = envelope.get("dataset")

    if not isinstance(encoded_dataset, Mapping):
        raise TestingIntegrityError(
            "Stored RUNTIME dataset payload is malformed."
        )

    actual_payload_hash = hashlib.sha256(
        _canonical_json(encoded_dataset)
    ).hexdigest()

    expected_payload_hash = str(
        envelope.get("payload_sha256", "")
    )

    if (
        not expected_payload_hash
        or actual_payload_hash != expected_payload_hash
    ):
        raise TestingIntegrityError(
            "Stored RUNTIME dataset failed its SHA-256 payload check."
        )

    restore = getattr(
        memory_engine,
        "_restore_json_compatible",
        None,
    )

    if not callable(restore):
        raise TestingDependencyError(
            "engine.memory dataset restoration helper is unavailable."
        )

    try:
        dataset = restore(dict(encoded_dataset))

    except Exception as error:
        raise TestingIntegrityError(
            "Stored RUNTIME dataset could not be restored."
        ) from error

    if not isinstance(dataset, Mapping):
        raise TestingIntegrityError(
            "Restored RUNTIME dataset is not a mapping."
        )

    restored = dict(dataset)

    if _identity_dict(restored.get("identity")) != expected_identity:
        raise PermissionError(
            "Restored dataset identity does not match the requested TradingBot."
        )

    # Important:
    # envelope.dataset_id is the registered storage ID.
    # dataset.dataset_id is the original content ID.
    # These are not necessarily identical.

    file_digest = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    verification = {
        "valid": True,
        "storage": "RUNTIME",
        "path": str(dataset_path),
        "payload_sha256": actual_payload_hash,
        "file_sha256": file_digest,
    }

    return restored, verification


def _load_checkpoint_from_model_record(
    market: str,
    model_version_id: str,
    *,
    identity: Any,
    model_record: Any,
) -> Tuple[Any, Any, Dict[str, Any], Path]:
    """
    Load model weights and embedded scaler directly from the .pth checkpoint.
    """

    _module_dependency(memory_engine, "engine.memory")

    artifact_uri = getattr(
        model_record,
        "artifact_uri",
        None,
    )

    if not artifact_uri:
        raise TestingIntegrityError(
            "Model registry record has no checkpoint path."
        )

    model_path = Path(
        str(artifact_uri)
    ).expanduser().resolve()

    model_root_getter = getattr(
        memory_engine,
        "model_dir",
        None,
    )

    if not callable(model_root_getter):
        raise TestingDependencyError(
            "engine.memory does not expose model_dir()."
        )

    model_root = Path(
        model_root_getter(
            market,
            identity=identity,
        )
    ).expanduser().resolve()

    try:
        model_path.relative_to(model_root)

    except ValueError as error:
        raise TestingIntegrityError(
            "Model checkpoint is outside the TradingBot market model directory."
        ) from error

    if not model_path.is_file():
        raise FileNotFoundError(
            "Model checkpoint is missing from MODELS/<MARKET>."
        )

    loader = getattr(
        memory_engine,
        "_safe_torch_load",
        None,
    )

    instantiate = getattr(
        memory_engine,
        "_instantiate_model",
        None,
    )

    restore_scaler = getattr(
        memory_engine,
        "_restore_checkpoint_scaler",
        None,
    )

    if not all(
        callable(item)
        for item in (loader, instantiate, restore_scaler)
    ):
        raise TestingDependencyError(
            "engine.memory does not expose the checkpoint and embedded-scaler loaders."
        )

    try:

        checkpoint = loader(model_path)

        if not isinstance(checkpoint, Mapping):
            raise TestingIntegrityError(
                "Model checkpoint is not a mapping."
            )

        checkpoint = dict(checkpoint)

        model = instantiate(checkpoint)

        scaler = restore_scaler(checkpoint)

    except TestingError:
        raise

    except Exception as error:
        raise TestingIntegrityError(
            "Model checkpoint or embedded scaler could not be restored."
        ) from error

    checkpoint["loaded_from"] = str(model_path)

    model.eval()

    return model, scaler, checkpoint, model_path


def _file_sha256(path: Path) -> str:
    """Calculate SHA-256 of the model checkpoint."""

    digest = hashlib.sha256()

    try:

        with path.open("rb") as handle:

            for chunk in iter(
                lambda: handle.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

    except OSError as error:
        raise TestingIntegrityError(
            "Could not calculate the model checkpoint SHA-256."
        ) from error

    return digest.hexdigest()

def run_model_version_test(
    market: str,
    model_version_id: str,
    *,
    identity: Any,
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
    calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    minimum_test_samples: int = DEFAULT_MINIMUM_TEST_SAMPLES,
    persist: bool = True,
    run_id: Optional[str] = None,
    trade_results: Any = None,
) -> Dict[str, Any]:
    """Test a registered autonomous .pth model on its linked held-out dataset."""
    _module_dependency(memory_engine, "engine.memory")
    _module_dependency(versions_engine, "engine.versions")

    normalized_market = str(market).strip().upper().replace("/", "_").replace("\\", "_")
    if not normalized_market:
        raise TestingValidationError("market cannot be empty.")
    selected_model_version = _safe_identifier(model_version_id, "model_version_id")
    resolved_identity = _load_identity(normalized_market, identity)
    identity_values = _identity_dict(resolved_identity)
    if identity_values["market"] != normalized_market:
        raise TestingValidationError("Requested market does not match the supplied TradingBot identity.")

    registry = versions_engine.get_default_registry()
    model_record = registry.get_version("model", selected_model_version, identity=resolved_identity)
    record_status = str(getattr(model_record, "status", "")).upper()
    if record_status in {"REJECTED", "RETIRED"}:
        raise TestingValidationError(f"Model version in {record_status} state cannot be tested.")
    metadata = getattr(model_record, "metadata", {})
    if not isinstance(metadata, Mapping) or str(metadata.get("model_target_schema", "")).strip().upper() != MODEL_TARGET_SCHEMA:
        raise TestingSchemaError("Model registry record does not identify an autonomous ACTION/ENTRY/SL/TP model.")
    if int(metadata.get("model_format_version", -1)) != MODEL_FORMAT_VERSION:
        raise TestingSchemaError("Model registry record has an incompatible model format version.")

    model_verification = registry.verify_artifact("model", selected_model_version, identity=resolved_identity)
    if not isinstance(model_verification, Mapping) or model_verification.get("valid") is not True:
        raise TestingIntegrityError("Model artifact failed its registered integrity check.")

    model, scaler, checkpoint, model_path = _load_checkpoint_from_model_record(
        normalized_market,
        selected_model_version,
        identity=resolved_identity,
        model_record=model_record,
    )
    training_summary = checkpoint.get("training_summary", {})
    if not isinstance(training_summary, Mapping):
        raise TestingSchemaError("Model training summary is malformed.")

    checkpoint_schema = str(
        training_summary.get("model_target_schema")
        or checkpoint.get("model_target_schema")
        or ""
    ).strip().upper()
    checkpoint_format = checkpoint.get("format_version", training_summary.get("model_format_version"))
    if checkpoint_schema != MODEL_TARGET_SCHEMA or int(checkpoint_format or -1) != MODEL_FORMAT_VERSION:
        raise TestingSchemaError("Model checkpoint target schema or format version is incompatible.")
    if checkpoint.get("identity") != identity_values:
        raise TestingValidationError("Model checkpoint identity does not match the requested TradingBot.")
    if str(checkpoint.get("market", "")).upper() != normalized_market:
        raise TestingSchemaError("Model checkpoint market does not match the requested market.")
    if str(checkpoint.get("model_version_id", "")) != selected_model_version:
        raise TestingIntegrityError("Model checkpoint ID does not match its registry record.")

    dataset_version_id = str(checkpoint.get("dataset_version_id") or "").strip()
    if not dataset_version_id:
        raise TestingSchemaError("Model checkpoint does not reference its RUNTIME training dataset.")
    dataset, dataset_verification = _load_runtime_dataset(dataset_version_id, identity=resolved_identity)
    if _extract_dataset_identity(dataset) != identity_values:
        raise TestingValidationError("Stored dataset belongs to another TradingBot identity.")
    if dataset.get("target") != MODEL_TARGET_SCHEMA or str(dataset.get("model_target_schema", "")).upper() != MODEL_TARGET_SCHEMA:
        raise TestingSchemaError("Stored dataset does not use the autonomous model target schema.")

    normalized_dataset = _normalize_dataset_arrays(dataset)
    dataset_feature_hash = normalized_dataset["feature_schema_hash"]
    model_feature_hash = (
        checkpoint.get("feature_schema_hash")
        or training_summary.get("feature_schema_hash")
        or metadata.get("feature_schema_hash")
    )
    if not model_feature_hash or str(model_feature_hash) != dataset_feature_hash:
        raise TestingSchemaError("Model feature schema hash does not match its linked RUNTIME dataset.")
    dataset_feature_names = normalized_dataset["feature_names"]
    model_feature_names = tuple(str(item) for item in (
        checkpoint.get("feature_names")
        or training_summary.get("feature_names")
        or training_summary.get("feature_order")
        or ()
    ))
    if not model_feature_names or model_feature_names != dataset_feature_names:
        raise TestingSchemaError("Model feature order does not match its linked RUNTIME dataset.")

    summary_dataset_version = training_summary.get("dataset_version_id")
    if summary_dataset_version and str(summary_dataset_version) != dataset_version_id:
        raise TestingIntegrityError("Model training summary references a different dataset version.")
    if str(training_summary.get("model_target_schema", "")).upper() != MODEL_TARGET_SCHEMA:
        raise TestingSchemaError("Model training summary does not use the autonomous target schema.")

    scaler_mean = np.asarray(getattr(scaler, "mean", []), dtype=np.float64).reshape(-1)
    scaler_std = np.asarray(getattr(scaler, "std", []), dtype=np.float64).reshape(-1)
    feature_width = int(normalized_dataset["features"].shape[1])
    if (
        scaler_mean.size != feature_width
        or scaler_std.size != feature_width
        or not np.all(np.isfinite(scaler_mean))
        or not np.all(np.isfinite(scaler_std))
        or np.any(scaler_std <= 0.0)
    ):
        raise TestingSchemaError("Embedded scaler dimensions or statistics do not match the RUNTIME dataset.")
    embedded_scaler_payload = checkpoint.get("scaler")
    if not isinstance(embedded_scaler_payload, Mapping):
        raise TestingIntegrityError("Model checkpoint does not contain an embedded scaler payload.")
    if checkpoint.get("scaler_format") != "engine_scaling":
        raise TestingSchemaError("Checkpoint does not contain the current engine scaling format.")
    scaler_digest = hashlib.sha256(_canonical_json(embedded_scaler_payload)).hexdigest()

    report = run_historical_test(
        model,
        scaler,
        dataset,
        model_version_id=selected_model_version,
        threshold=threshold,
        calibration_bins=calibration_bins,
        minimum_test_samples=minimum_test_samples,
        identity=resolved_identity,
        run_id=run_id,
        persist=False,
        trade_results=trade_results,
    )

    model_hash = _file_sha256(model_path)
    registered_model_hash = getattr(model_record, "artifact_sha256", None)
    if registered_model_hash and model_hash.lower() != str(registered_model_hash).lower():
        raise TestingIntegrityError("Model checkpoint changed after registry verification.")

    validation_available = training_summary.get("validation_available") is True
    report.update({
        "market": normalized_market,
        "model_version_status": record_status,
        "model_artifact_sha256": getattr(model_record, "artifact_sha256", None) or model_hash,
        "dataset_version_id": dataset_version_id,
        "dataset_artifact_sha256": dataset_verification["file_sha256"],
        "scaler_version_id": checkpoint.get("scaler_version_id"),
        "scaler_artifact_sha256": scaler_digest,
        "training_selection_metric": training_summary.get("selection_metric"),
        "training_validation_available": validation_available,
        "dataset_storage": "RUNTIME",
        "scaler_storage": "EMBEDDED_PTH",
        "version_integrity": {
            "model": {**dict(model_verification), "file_sha256": model_hash, "path": str(model_path)},
            "dataset": dataset_verification,
            "scaler": {"valid": True, "embedded": True, "sha256": scaler_digest},
        },
    })
    if not validation_available:
        report["approval_gate"] = dict(report.get("approval_gate", {}))
        reasons = list(report["approval_gate"].get("blocking_reasons", []))
        reasons.append("MODEL_TRAINING_DID_NOT_USE_VALIDATION_SPLIT")
        report["approval_gate"]["blocking_reasons"] = reasons
        report["approval_gate"]["passed"] = False
        report["approval_gate"]["approval_eligible"] = False

    if persist:
        report["persistence"] = _persist_test_report(report, identity_values)
    return report


def run_testing(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Compatibility alias for versioned autonomous historical model testing."""
    return run_model_version_test(*args, **kwargs)


# ============================================================================
# IMMUTABLE TEST REPORT STORAGE
# ============================================================================

def _identity_lock_key(identity: Mapping[str, str]) -> str:
    encoded = json.dumps(dict(identity), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _get_identity_lock(identity: Mapping[str, str]) -> threading.RLock:
    key = _identity_lock_key(identity)
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


def _results_root(identity: Mapping[str, str]) -> Path:
    """
    Return the exact TradingBot RUNTIME directory for historical tests.
    """

    _module_dependency(memory_engine, "engine.memory")

    getter = getattr(
        memory_engine,
        "get_runtime_dir",
        None,
    )

    resolver = getattr(
        memory_engine,
        "_resolve_memory_identity",
        None,
    )

    if not callable(getter) or not callable(resolver):
        raise TestingDependencyError(
            "engine.memory does not expose the RUNTIME identity resolver."
        )

    try:

        resolved_identity = resolver(
            str(identity["market"]),
            identity=identity,
        )

        if _identity_dict(resolved_identity) != _identity_dict(identity):
            raise TestingValidationError(
                "Resolved RUNTIME identity does not match the requested TradingBot."
            )

        root = Path(
            getter(resolved_identity)
        ).expanduser().resolve()

    except TestingError:
        raise

    except Exception as error:
        raise TestingDependencyError(
            "TradingBot RUNTIME directory could not be resolved."
        ) from error

    return root

def _atomic_create(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        os.link(temporary, path)
    except FileExistsError as error:
        raise TestingIntegrityError("An immutable test report with this ID already exists.") from error
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    payload = _canonical_json(record) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.seek(0, os.SEEK_END)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass


def _persist_test_report(report: Mapping[str, Any], identity: Mapping[str, str]) -> Dict[str, Any]:
    normalized_identity = _identity_dict(identity)
    testing_run_id = _safe_identifier(report.get("testing_run_id"), "testing_run_id")
    root = _results_root(normalized_identity) / TEST_RUN_DIRECTORY
    report_path = root / f"{testing_run_id}.json"
    encoded = _canonical_json(report)
    digest = hashlib.sha256(encoded).hexdigest()
    lock = _get_identity_lock(normalized_identity)
    with lock:
        _atomic_create(report_path, encoded)
        event = {
            "schema_version": MODULE_SCHEMA_VERSION,
            "event_id": _generated_id("testing_event"),
            "event_type": "HISTORICAL_TEST_COMPLETED",
            "testing_run_id": testing_run_id,
            "timestamp": _utc_now(),
            "identity": normalized_identity,
            "model_version_id": report.get("model_version_id"),
            "dataset_version_id": report.get("dataset_version_id"),
            "scaler_version_id": report.get("scaler_version_id"),
            "sample_count": report.get("sample_count"),
            "report_path": str(report_path),
            "report_sha256": digest,
        }
        try:
            _append_jsonl(root / TEST_RUN_LOG_FILENAME, event)
        except Exception:
            try:
                report_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return {
        "persisted": True,
        "report_path": str(report_path),
        "report_sha256": digest,
        "event_log_path": str(root / TEST_RUN_LOG_FILENAME),
    }


def list_testing_runs(*, identity: Any, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """List append-only historical test records for one TradingBot."""
    normalized_identity = _identity_dict(identity)
    if limit is not None and (isinstance(limit, bool) or int(limit) < 1):
        raise TestingValidationError("limit must be a positive integer when supplied.")
    log_path = _results_root(normalized_identity) / TEST_RUN_DIRECTORY / TEST_RUN_LOG_FILENAME
    if not log_path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise TestingIntegrityError(f"Testing event log is malformed at line {line_number}.") from error
            if not isinstance(record, Mapping):
                raise TestingIntegrityError(f"Testing event log contains an invalid record at line {line_number}.")
            record_identity = record.get("identity")

            if not isinstance(record_identity, Mapping):
                raise TestingIntegrityError(
                    f"Testing event log contains an invalid identity at line {line_number}."
                )

            # PC TradingBots can share one market RUNTIME.
            # Ignore records belonging to other TradingBots.

            if dict(record_identity) != normalized_identity:
                continue

            records.append(dict(record))
            
    records.sort(key=lambda item: str(item.get("timestamp", "")), reverse=True)
    return records[: int(limit)] if limit is not None else records


def load_test_report(testing_run_id: str, *, identity: Any, verify: bool = True) -> Dict[str, Any]:
    """Load one immutable historical test report and verify its recorded checksum."""
    normalized_identity = _identity_dict(identity)
    selected_id = _safe_identifier(testing_run_id, "testing_run_id")
    log_records = list_testing_runs(identity=normalized_identity)
    matching = [item for item in log_records if item.get("testing_run_id") == selected_id]
    if len(matching) != 1:
        raise FileNotFoundError("Historical test report was not found for this TradingBot.")
    event = matching[0]
    path = Path(str(event.get("report_path", ""))).resolve()
    expected_root = (_results_root(normalized_identity) / TEST_RUN_DIRECTORY).resolve()
    try:
        path.relative_to(expected_root)
    except ValueError as error:
        raise TestingIntegrityError("Stored test report path escapes the TradingBot RESULTS directory.") from error
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise TestingIntegrityError("Stored historical test report cannot be read.") from error
    digest = hashlib.sha256(payload).hexdigest()
    if verify and digest != event.get("report_sha256"):
        raise TestingIntegrityError("Historical test report failed its SHA-256 integrity check.")
    try:
        report = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TestingIntegrityError("Historical test report is not valid JSON.") from error
    if not isinstance(report, Mapping) or report.get("identity") != normalized_identity:
        raise TestingIntegrityError("Historical test report identity does not match the requested TradingBot.")
    return {**dict(report), "report_verification": {"valid": digest == event.get("report_sha256"), "sha256": digest}}


# ============================================================================
# PUBLIC EXPORTS
# ============================================================================

__all__ = [
    "MODULE_SCHEMA_VERSION",
    "MODEL_TARGET_SCHEMA",
    "DATASET_TARGET_NAME",
    "MODEL_FORMAT_VERSION",
    "ACTION_CLASSES",
    "ACTION_TO_INDEX",
    "INDEX_TO_ACTION",
    "PRICE_TARGET_FIELDS",
    "PRICE_TARGET_UNITS",
    "TEST_RUN_DIRECTORY",
    "TEST_RUN_LOG_FILENAME",
    "TestingError",
    "TestingValidationError",
    "TestingDependencyError",
    "TestingIntegrityError",
    "TestingSchemaError",
    "run_historical_test",
    "run_model_version_test",
    "run_testing",
    "list_testing_runs",
    "load_test_report",
]
