"""Controlled, immutable fine-tuning for approved Spectline TP-before-SL models."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import copy
import hashlib
import importlib
import json
import math
import os
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================================
# MODULE DEPENDENCIES
# ============================================================================

try:
    from . import memory as memory_engine
    from . import model as model_engine
    from . import scaling as scaling_engine
    from . import versions as versions_engine
except ImportError:
    try:
        from engine import memory as memory_engine
        from engine import model as model_engine
        from engine import scaling as scaling_engine
        from engine import versions as versions_engine
    except ImportError:
        memory_engine = None
        model_engine = None
        scaling_engine = None
        versions_engine = None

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
                raise ImportError("The project client.py identity resolver is unavailable.")
            values = {
                "user_id": user_id,
                "market": normalize_market(market),
                "strategy_id": strategy_id,
                "tradingbot_id": tradingbot_id,
            }
            missing = [key for key, value in values.items() if value is None or not str(value).strip()]
            if missing:
                raise ValueError("A complete TradingBot identity is required: " + ", ".join(missing))
            return memory_engine.ClientIdentity(**{key: str(value) for key, value in values.items()})


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

MODULE_SCHEMA_VERSION = 2
MODEL_FORMAT_VERSION = 5
MODEL_TARGET_SCHEMA = "AUTONOMOUS_ACTION_ENTRY_SL_TP_V1"
DATASET_TARGET_NAME = MODEL_TARGET_SCHEMA
ACTION_CLASSES = ("WAIT", "BUY", "SELL")
ACTION_TO_INDEX = {name: index for index, name in enumerate(ACTION_CLASSES)}
PRICE_TARGET_FIELDS = ("entry", "stop_loss", "take_profit")
FINETUNE_RUN_ARTIFACT_TYPE = "training_run"
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_BACKBONE_LR_MULTIPLIER = 0.25
DEFAULT_WEIGHT_DECAY = 1e-5
DEFAULT_EARLY_STOPPING_PATIENCE = 5
DEFAULT_MIN_DELTA = 1e-4
DEFAULT_REPLAY_SAMPLES_PER_CLASS = 256
DEFAULT_HEAD_ONLY_EPOCHS = 2
DEFAULT_VALIDATION_LOSS_TOLERANCE = 0.01
DEFAULT_MAX_GRADIENT_NORM = 0.5
DEFAULT_ACTION_LOSS_WEIGHT = 1.0
DEFAULT_PRICE_LOSS_WEIGHT = 1.0
DEFAULT_OUTCOME_LOSS_WEIGHT = 0.15
DEFAULT_CONFIDENCE_THRESHOLD = 0.50
DEFAULT_SEED = 42


# ============================================================================
# ERRORS AND CONFIGURATION
# ============================================================================

class FinetuneError(RuntimeError):
    """Base exception for controlled fine-tuning operations."""


class FinetuneValidationError(FinetuneError, ValueError):
    """Raised when a fine-tuning request violates the model lifecycle contract."""


class FinetuneDependencyError(FinetuneError, ImportError):
    """Raised when a required Spectline engine module is unavailable."""


class FinetuneIntegrityError(FinetuneError):
    """Raised when an immutable dependency fails an integrity check."""


class FinetuneInProgressError(FinetuneError):
    """Raised when another fine-tuning run is active for the same TradingBot."""


@dataclass(frozen=True)
class FinetuneConfig:
    """Validated settings for one incremental model update."""

    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    backbone_lr_multiplier: float = DEFAULT_BACKBONE_LR_MULTIPLIER
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    patience: int = DEFAULT_EARLY_STOPPING_PATIENCE
    min_delta: float = DEFAULT_MIN_DELTA
    replay_samples_per_class: int = DEFAULT_REPLAY_SAMPLES_PER_CLASS
    head_only_epochs: int = DEFAULT_HEAD_ONLY_EPOCHS
    validation_loss_tolerance: float = DEFAULT_VALIDATION_LOSS_TOLERANCE
    max_gradient_norm: float = DEFAULT_MAX_GRADIENT_NORM
    action_loss_weight: float = DEFAULT_ACTION_LOSS_WEIGHT
    price_loss_weight: float = DEFAULT_PRICE_LOSS_WEIGHT
    outcome_loss_weight: float = DEFAULT_OUTCOME_LOSS_WEIGHT
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        integer_fields = ("epochs", "batch_size", "patience", "replay_samples_per_class", "head_only_epochs", "seed")
        for field_name in integer_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool):
                raise FinetuneValidationError(f"{field_name} must be an integer.")
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise FinetuneValidationError(f"{field_name} must be an integer.") from error
            if not math.isfinite(numeric) or not numeric.is_integer():
                raise FinetuneValidationError(f"{field_name} must be an integer.")
            if field_name in {"epochs", "batch_size"} and numeric <= 0:
                raise FinetuneValidationError(f"{field_name} must be positive.")
            if field_name in {"patience", "replay_samples_per_class", "head_only_epochs", "seed"} and numeric < 0:
                raise FinetuneValidationError(f"{field_name} cannot be negative.")
            object.__setattr__(self, field_name, int(numeric))
        if self.head_only_epochs > self.epochs:
            raise FinetuneValidationError("head_only_epochs cannot exceed epochs.")

        numeric_fields = (
            "learning_rate",
            "backbone_lr_multiplier",
            "weight_decay",
            "min_delta",
            "validation_loss_tolerance",
            "max_gradient_norm",
            "action_loss_weight",
            "price_loss_weight",
            "outcome_loss_weight",
        )
        for field_name in numeric_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool):
                raise FinetuneValidationError(f"{field_name} must be numeric.")
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise FinetuneValidationError(f"{field_name} must be numeric.") from error
            if not math.isfinite(numeric):
                raise FinetuneValidationError(f"{field_name} must be finite.")
            object.__setattr__(self, field_name, numeric)
        if self.learning_rate <= 0.0:
            raise FinetuneValidationError("learning_rate must be positive.")
        if self.backbone_lr_multiplier < 0.0:
            raise FinetuneValidationError("backbone_lr_multiplier cannot be negative.")
        if self.weight_decay < 0.0 or self.min_delta < 0.0:
            raise FinetuneValidationError("weight_decay and min_delta cannot be negative.")
        if self.validation_loss_tolerance < 0.0:
            raise FinetuneValidationError("validation_loss_tolerance cannot be negative.")
        if self.max_gradient_norm <= 0.0:
            raise FinetuneValidationError("max_gradient_norm must be positive.")
        if any(value < 0.0 for value in (self.action_loss_weight, self.price_loss_weight, self.outcome_loss_weight)):
            raise FinetuneValidationError("Multi-output loss weights cannot be negative.")
        if not any(value > 0.0 for value in (self.action_loss_weight, self.price_loss_weight, self.outcome_loss_weight)):
            raise FinetuneValidationError("At least one multi-output loss weight must be positive.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================================
# IDENTITY, TIME AND SERIALIZATION HELPERS
# ============================================================================

_THREAD_LOCKS: Dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_identifier(value: Any, name: str) -> str:
    normalized = str(value or "").strip()
    if not normalized or len(normalized) > 128 or normalized in {".", ".."}:
        raise FinetuneValidationError(f"{name} must be a non-empty safe identifier.")
    if any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._+-" for character in normalized):
        raise FinetuneValidationError(f"{name} contains unsupported characters.")
    return normalized


def _generated_id(prefix: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{timestamp}_{uuid.uuid4().hex[:12]}"


def _identity_dict(identity: Any) -> Dict[str, str]:
    if isinstance(identity, Mapping):
        raw = dict(identity)
    else:
        method = getattr(identity, "as_dict", None)
        if not callable(method):
            raise FinetuneValidationError("identity must be a mapping or expose as_dict().")
        raw = method()
    required = ("user_id", "market", "strategy_id", "tradingbot_id")
    missing = [field for field in required if raw.get(field) is None or not str(raw[field]).strip()]
    if missing:
        raise FinetuneValidationError("A complete TradingBot identity is required: " + ", ".join(missing))
    return {
        "user_id": str(raw["user_id"]).strip(),
        "market": normalize_market(raw["market"]),
        "strategy_id": str(raw["strategy_id"]).strip(),
        "tradingbot_id": str(raw["tradingbot_id"]).strip(),
    }


def _resolve_identity(
    market: str,
    identity: Any = None,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> Any:
    _require_dependencies()
    resolver = getattr(memory_engine, "_resolve_memory_identity", None)
    if callable(resolver):
        return resolver(
            normalize_market(market),
            identity=identity,
            user_id=user_id,
            strategy_id=strategy_id,
            tradingbot_id=tradingbot_id,
        )
    if identity is not None:
        values = _identity_dict(identity)
        if values["market"] != normalize_market(market):
            raise FinetuneValidationError("Identity market does not match the requested market.")
        return resolve_identity(
            market=values["market"],
            user_id=values["user_id"],
            strategy_id=values["strategy_id"],
            tradingbot_id=values["tradingbot_id"],
        )
    return resolve_identity(
        market=normalize_market(market),
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )


def _require_dependencies() -> None:
    missing = [
        name
        for module, name in (
            (memory_engine, "engine.memory"),
            (model_engine, "engine.model"),
            (scaling_engine, "engine.scaling"),
            (versions_engine, "engine.versions"),
        )
        if module is None
    ]
    if missing:
        raise FinetuneDependencyError("Required engine modules are unavailable: " + ", ".join(missing))


def _identity_lock_key(identity: Mapping[str, str]) -> str:
    encoded = json.dumps(dict(identity), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _identity_lock(identity: Mapping[str, str]) -> threading.Lock:
    key = _identity_lock_key(identity)
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


def _record_dict(record: Any) -> Dict[str, Any]:
    if isinstance(record, Mapping):
        return dict(record)
    method = getattr(record, "to_dict", None)
    if callable(method):
        result = method()
        if isinstance(result, Mapping):
            return dict(result)
    raise FinetuneValidationError("Version registry returned an invalid record.")


def _version_status(record: Any) -> str:
    if isinstance(record, Mapping):
        value = record.get("status")
    else:
        value = getattr(record, "status", None)
    return str(value or "").strip().upper()


def _parse_time(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise FinetuneValidationError(f"{name} must be a valid Unix timestamp.")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise FinetuneValidationError(f"{name} must be a valid Unix timestamp.") from error
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise FinetuneValidationError(f"{name} must be a finite integer timestamp.")
    return int(numeric)


def _sha256_indices(indices: Sequence[int]) -> str:
    payload = json.dumps([int(item) for item in indices], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ============================================================================
# DATASET AND SCALER VALIDATION
# ============================================================================

def _extract_feature_hash(dataset: Mapping[str, Any]) -> Optional[str]:
    schema = dataset.get("feature_schema", {})
    value = schema.get("sha256") if isinstance(schema, Mapping) else None
    value = value or dataset.get("feature_schema_hash")
    return str(value) if value else None


def _dataset_identity(dataset: Mapping[str, Any]) -> Dict[str, str]:
    return _identity_dict(dataset.get("identity"))


def _normalise_dataset(dataset: Mapping[str, Any], *, label: str) -> Dict[str, Any]:
    """Validate and normalize one autonomous multi-output dataset."""
    if not isinstance(dataset, Mapping):
        raise FinetuneValidationError(f"{label} dataset must be a mapping.")

    raw_target = str(dataset.get("target", "")).strip().upper()
    declared_schema = str(dataset.get("model_target_schema", "")).strip().upper()
    if raw_target != DATASET_TARGET_NAME or declared_schema != MODEL_TARGET_SCHEMA:
        raise FinetuneValidationError(
            f"{label} dataset must use the autonomous {MODEL_TARGET_SCHEMA} schema. "
            "Legacy TP_BEFORE_SL binary datasets cannot be used for autonomous fine-tuning."
        )

    normalizer = getattr(model_engine, "_normalize_training_dataset", None)
    if not callable(normalizer):
        raise FinetuneDependencyError("engine.model._normalize_training_dataset is unavailable.")
    try:
        normalized = normalizer(dataset)
    except Exception as error:
        raise FinetuneValidationError(f"{label} dataset failed autonomous schema validation: {error}") from error
    if not isinstance(normalized, Mapping):
        raise FinetuneValidationError(f"{label} dataset normalization returned an invalid object.")

    required = (
        "features", "action_targets", "price_targets", "price_target_masks",
        "sample_weights", "outcome_targets", "outcome_mask", "train_indices",
        "validation_indices", "test_indices", "feature_names", "sample_metadata",
        "label_metadata",
    )
    missing = [key for key in required if key not in normalized]
    if missing:
        raise FinetuneValidationError(f"{label} dataset is missing normalized fields: {', '.join(missing)}")

    features = np.asarray(normalized["features"], dtype=np.float32)
    actions = np.asarray(normalized["action_targets"], dtype=np.int64).reshape(-1)
    prices = np.asarray(normalized["price_targets"], dtype=np.float32)
    price_masks = np.asarray(normalized["price_target_masks"], dtype=bool)
    weights = np.asarray(normalized["sample_weights"], dtype=np.float32).reshape(-1)
    outcomes = np.asarray(normalized["outcome_targets"], dtype=np.int64).reshape(-1)
    outcome_mask = np.asarray(normalized["outcome_mask"], dtype=bool).reshape(-1)

    sample_count = int(features.shape[0]) if features.ndim == 2 else -1
    if sample_count <= 0:
        raise FinetuneValidationError(f"{label} dataset must contain a non-empty feature matrix.")
    if actions.shape != (sample_count,) or not np.all(np.isin(actions, (0, 1, 2))):
        raise FinetuneValidationError(f"{label} dataset action targets must use WAIT=0, BUY=1 or SELL=2.")
    if prices.shape != (sample_count, 3) or price_masks.shape != (sample_count, 3):
        raise FinetuneValidationError(f"{label} dataset price targets and masks must have shape (samples, 3).")
    if weights.shape != (sample_count,) or not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise FinetuneValidationError(f"{label} dataset sample weights must be finite and positive.")
    if outcomes.shape != (sample_count,) or outcome_mask.shape != (sample_count,):
        raise FinetuneValidationError(f"{label} dataset outcome targets do not align with sample rows.")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(prices)):
        raise FinetuneValidationError(f"{label} dataset contains non-finite numeric values.")

    train_indices = np.asarray(normalized["train_indices"], dtype=np.int64)
    validation_indices = np.asarray(normalized["validation_indices"], dtype=np.int64)
    if train_indices.size == 0:
        raise FinetuneValidationError(f"{label} dataset requires a non-empty chronological training split.")
    if validation_indices.size == 0:
        raise FinetuneValidationError(f"{label} dataset requires a non-empty chronological validation split.")

    result = dict(normalized)
    result["features"] = features
    result["action_targets"] = actions
    result["price_targets"] = prices
    result["price_target_masks"] = price_masks
    result["sample_weights"] = weights
    result["outcome_targets"] = outcomes
    result["outcome_mask"] = outcome_mask
    return result

def _sample_times(dataset: Mapping[str, Any], indices: Sequence[int]) -> List[int]:
    rows = dataset.get("sample_metadata", [])
    result: List[int] = []
    for index in indices:
        try:
            result.append(_parse_time(rows[int(index)]["decision_time"], "decision_time"))
        except (IndexError, KeyError, TypeError) as error:
            raise FinetuneValidationError("Dataset sample metadata is missing decision_time values.") from error
    return result


def _outcome_known_times(dataset: Mapping[str, Any], indices: Sequence[int]) -> List[int]:
    """Return the time at which every selected training label became available."""
    sample_rows = dataset.get("sample_metadata", [])
    label_rows = dataset.get("label_metadata", [])
    result: List[int] = []
    for index in indices:
        try:
            sample = sample_rows[int(index)]
            label = label_rows[int(index)]
            value = None
            if isinstance(sample, Mapping):
                value = sample.get("label_available_at") or sample.get("outcome_known_at")
            if value is None and isinstance(label, Mapping):
                value = label.get("label_available_at") or label.get("outcome_known_at")
            if value is None:
                raise KeyError("label_available_at")
            result.append(_parse_time(value, "label_available_at"))
        except (IndexError, KeyError, TypeError) as error:
            raise FinetuneValidationError(
                "Dataset metadata is missing label availability timestamps."
            ) from error
    return result


def _trade_keys(dataset: Mapping[str, Any], indices: Sequence[int]) -> set[str]:
    """Collect stable trade and setup identifiers across sample and label metadata."""
    sample_rows = dataset.get("sample_metadata", [])
    label_rows = dataset.get("label_metadata", [])
    keys: set[str] = set()
    for index in indices:
        for rows in (sample_rows, label_rows):
            try:
                row = rows[int(index)]
            except (IndexError, TypeError):
                continue
            if not isinstance(row, Mapping):
                continue
            for field_name in ("trade_id", "setup_id"):
                value = row.get(field_name)
                if value is not None and str(value).strip():
                    keys.add(f"{field_name}:{str(value).strip()}")
    return keys

def _validate_dataset_identity(dataset: Mapping[str, Any], identity: Mapping[str, str], label: str) -> None:
    if _dataset_identity(dataset) != dict(identity):
        raise FinetuneValidationError(f"{label} dataset belongs to another customer or TradingBot.")


def _validate_feature_contract(
    parent_dataset: Mapping[str, Any],
    new_dataset: Mapping[str, Any],
    scaler: Any,
    model: Any,
) -> Dict[str, Any]:
    """Verify feature order, scaler provenance and autonomous model heads."""
    parent_names = tuple(str(item) for item in parent_dataset.get("feature_names", ()))
    new_names = tuple(str(item) for item in new_dataset.get("feature_names", ()))
    if not parent_names or parent_names != new_names:
        raise FinetuneValidationError(
            "Fine-tuning requires exactly the same ordered feature names as the parent model."
        )

    parent_hash = _extract_feature_hash(parent_dataset)
    new_hash = _extract_feature_hash(new_dataset)
    scaler_hash = getattr(scaler, "feature_schema_hash", None)
    if not parent_hash or not new_hash or parent_hash != new_hash:
        raise FinetuneValidationError("Parent and incremental dataset feature schema hashes must match.")
    if scaler_hash and str(scaler_hash) != new_hash:
        raise FinetuneValidationError("Parent scaler feature schema does not match the incremental dataset.")

    scaler_names = tuple(str(item) for item in getattr(scaler, "feature_names", ()) or ())
    if scaler_names != new_names:
        raise FinetuneValidationError("Parent scaler feature order does not match the incremental dataset.")
    feature_count = int(np.asarray(new_dataset["features"]).shape[1])
    scaler_count = int(getattr(scaler, "feature_count", np.asarray(getattr(scaler, "mean", [])).size))
    if scaler_count != feature_count:
        raise FinetuneValidationError("Parent scaler width does not match the incremental dataset.")
    if str(getattr(scaler, "fit_scope", "")).upper() != "TRAIN_SPLIT_ONLY":
        raise FinetuneValidationError("Parent scaler was not fitted exclusively on its original training split.")

    if str(getattr(model, "model_target_schema", "")).upper() != MODEL_TARGET_SCHEMA:
        raise FinetuneValidationError(
            "Parent checkpoint is not an autonomous multi-output model. "
            "Legacy binary TP_BEFORE_SL models cannot be fine-tuned with this file."
        )
    if int(getattr(model, "architecture_version", -1)) != MODEL_FORMAT_VERSION:
        raise FinetuneValidationError("Parent model architecture version is incompatible with autonomous fine-tuning.")
    if int(getattr(model, "input_size", -1)) != feature_count:
        raise FinetuneValidationError("Incremental dataset feature count does not match the parent model input size.")

    expected_heads = {"action_head": 3, "price_head": 3, "outcome_head": 1}
    for head_name, expected_width in expected_heads.items():
        head = getattr(model, head_name, None)
        if not isinstance(head, nn.Module) or int(getattr(head, "out_features", -1)) != expected_width:
            raise FinetuneValidationError(
                f"Parent model is missing the compatible {head_name} multi-output head."
            )
    if not isinstance(getattr(model, "backbone", None), nn.Module):
        raise FinetuneValidationError("Parent model does not expose the expected backbone module.")

    parent_schema = parent_dataset.get("feature_schema", {})
    new_schema = new_dataset.get("feature_schema", {})
    if isinstance(parent_schema, Mapping) and isinstance(new_schema, Mapping):
        for key in ("version", "kind", "timeframe_order"):
            if key in parent_schema and key in new_schema and parent_schema.get(key) != new_schema.get(key):
                raise FinetuneValidationError(f"Feature schema metadata differs for '{key}'.")

    return {
        "feature_count": feature_count,
        "feature_schema_hash": new_hash,
        "feature_names": list(new_names),
        "model_format_version": MODEL_FORMAT_VERSION,
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "action_classes": list(ACTION_CLASSES),
        "price_target_fields": list(PRICE_TARGET_FIELDS),
    }


def _validate_incremental_chronology(
    parent_dataset: Mapping[str, Any],
    new_dataset: Mapping[str, Any],
    parent_normalized: Mapping[str, Any],
    new_normalized: Mapping[str, Any],
) -> Dict[str, Any]:
    """Require incremental decisions and their labels to follow parent training data."""
    parent_train = np.asarray(parent_normalized["train_indices"], dtype=np.int64)
    new_train = np.asarray(new_normalized["train_indices"], dtype=np.int64)
    new_validation = np.asarray(new_normalized["validation_indices"], dtype=np.int64)
    if parent_train.size == 0 or new_train.size == 0 or new_validation.size == 0:
        raise FinetuneValidationError("Parent and incremental datasets require training and validation rows.")

    parent_decisions = _sample_times(parent_dataset, parent_train)
    new_decisions = _sample_times(new_dataset, new_train)
    parent_known = _outcome_known_times(parent_dataset, parent_train)
    new_known = _outcome_known_times(new_dataset, new_train)
    validation_decisions = _sample_times(new_dataset, new_validation)

    parent_latest_decision = max(parent_decisions)
    new_earliest_decision = min(new_decisions)
    parent_latest_known = max(parent_known)
    new_latest_known = max(new_known)
    new_validation_start = min(validation_decisions)

    if new_earliest_decision <= parent_latest_decision:
        raise FinetuneValidationError(
            "Incremental training decisions must start strictly after the parent model's training decisions."
        )
    if parent_latest_known >= new_earliest_decision:
        raise FinetuneValidationError(
            "All parent training labels must be available before the first incremental decision."
        )
    if new_latest_known >= new_validation_start:
        raise FinetuneValidationError(
            "Incremental training labels must be available before the validation period starts."
        )

    overlap = _trade_keys(parent_dataset, parent_train).intersection(_trade_keys(new_dataset, new_train))
    if overlap:
        raise FinetuneValidationError(
            "Incremental training data contains trades or setups already used by the parent model."
        )

    return {
        "parent_training_decision_range": {
            "start": min(parent_decisions),
            "end": parent_latest_decision,
        },
        "parent_training_label_available_at_max": parent_latest_known,
        "incremental_training_decision_range": {
            "start": new_earliest_decision,
            "end": max(new_decisions),
        },
        "incremental_training_label_available_at_max": new_latest_known,
        "incremental_validation_decision_range": {
            "start": new_validation_start,
            "end": max(validation_decisions),
        },
        "new_training_sample_count": int(len(new_train)),
        "new_validation_sample_count": int(len(new_validation)),
    }


# ============================================================================
# REPLAY SELECTION AND MULTI-OUTPUT MODEL HELPERS
# ============================================================================

def _select_replay_indices(
    targets: np.ndarray,
    train_indices: np.ndarray,
    samples_per_class: int,
    seed: int,
) -> np.ndarray:
    """Select a reproducible replay sample across WAIT, BUY and SELL classes."""
    if samples_per_class <= 0:
        return np.empty(0, dtype=np.int64)
    values = np.asarray(targets, dtype=np.int64).reshape(-1)
    indices = np.asarray(train_indices, dtype=np.int64).reshape(-1)
    if indices.size == 0:
        return np.empty(0, dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= values.size):
        raise FinetuneValidationError("Replay indices contain an out-of-range row.")

    generator = np.random.default_rng(int(seed))
    selected: List[int] = []
    for class_value in (0, 1, 2):
        candidates = indices[values[indices] == class_value]
        if candidates.size == 0:
            continue
        if candidates.size <= samples_per_class:
            chosen = candidates
        else:
            chosen = np.sort(
                generator.choice(candidates, size=int(samples_per_class), replace=False)
            )
        selected.extend(int(item) for item in chosen)
    return np.asarray(sorted(set(selected)), dtype=np.int64)


def _set_backbone_trainable(model: Any, trainable: bool) -> None:
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, nn.Module):
        raise FinetuneValidationError("Parent model does not expose the expected backbone module.")
    for parameter in backbone.parameters():
        parameter.requires_grad_(bool(trainable))


def _target_mapping_from_batch(batch: Sequence[torch.Tensor]) -> Dict[str, torch.Tensor]:
    features, actions, prices, masks, weights, outcomes, outcome_mask = batch
    return {
        "action_targets": actions,
        "price_targets": prices,
        "price_target_masks": masks,
        "sample_weights": weights,
        "outcome_targets": outcomes,
        "outcome_mask": outcome_mask,
    }


def _evaluate_multi_output(
    model: Any,
    features: np.ndarray,
    normalized: Mapping[str, Any],
    indices: np.ndarray,
    config: FinetuneConfig,
) -> Dict[str, Any]:
    """Evaluate action, price and outcome heads on one fixed split."""
    selected = np.asarray(indices, dtype=np.int64).reshape(-1)
    if selected.size == 0:
        raise FinetuneValidationError("Fine-tuning requires a non-empty validation split.")

    actions = np.asarray(normalized["action_targets"], dtype=np.int64)[selected]
    prices = np.asarray(normalized["price_targets"], dtype=np.float32)[selected]
    masks = np.asarray(normalized["price_target_masks"], dtype=bool)[selected]
    weights = np.asarray(normalized["sample_weights"], dtype=np.float32)[selected]
    outcomes = np.asarray(normalized["outcome_targets"], dtype=np.int64)[selected]
    outcome_mask = np.asarray(normalized["outcome_mask"], dtype=bool)[selected]
    feature_matrix = np.asarray(features, dtype=np.float32)
    total_rows = int(np.asarray(normalized["action_targets"]).shape[0])
    if feature_matrix.ndim != 2:
        raise FinetuneValidationError("Validation features must be a two-dimensional matrix.")
    if feature_matrix.shape[0] == total_rows:
        matrix = feature_matrix[selected]
    elif feature_matrix.shape[0] == selected.size:
        matrix = feature_matrix
    else:
        raise FinetuneValidationError("Validation feature rows do not align with the selected dataset split.")

    model.eval()
    losses: List[float] = []
    action_truth: List[np.ndarray] = []
    action_prediction: List[np.ndarray] = []
    confidence_values: List[np.ndarray] = []
    price_errors: List[np.ndarray] = []
    outcome_truth: List[np.ndarray] = []
    outcome_prediction: List[np.ndarray] = []

    batch_size = max(1, min(1024, int(config.batch_size) * 4))
    with torch.no_grad():
        for offset in range(0, len(selected), batch_size):
            end = min(len(selected), offset + batch_size)
            batch_x = torch.from_numpy(matrix[offset:end].astype(np.float32, copy=False))
            batch_actions = torch.from_numpy(actions[offset:end].astype(np.int64, copy=False))
            batch_prices = torch.from_numpy(prices[offset:end].astype(np.float32, copy=False))
            batch_masks = torch.from_numpy(masks[offset:end].astype(np.bool_, copy=False))
            batch_weights = torch.from_numpy(weights[offset:end].astype(np.float32, copy=False))
            batch_outcomes = torch.from_numpy(outcomes[offset:end].astype(np.float32, copy=False))
            batch_outcome_mask = torch.from_numpy(outcome_mask[offset:end].astype(np.bool_, copy=False))
            target_map = {
                "action_targets": batch_actions,
                "price_targets": batch_prices,
                "price_target_masks": batch_masks,
                "sample_weights": batch_weights,
                "outcome_targets": batch_outcomes,
                "outcome_mask": batch_outcome_mask,
            }
            output = model(batch_x)
            loss, _ = model_engine.compute_loss(
                output,
                target_map,
                action_loss_weight=config.action_loss_weight,
                price_loss_weight=config.price_loss_weight,
                outcome_loss_weight=config.outcome_loss_weight,
            )
            if not torch.isfinite(loss):
                raise FinetuneIntegrityError("Model produced a non-finite validation loss.")
            losses.append(float(loss.detach().cpu().item()) * int(end - offset))

            probabilities = output.get("action_probabilities")
            if not isinstance(probabilities, torch.Tensor):
                raise FinetuneValidationError("Autonomous model did not return action probabilities.")
            action_truth.append(batch_actions.cpu().numpy())
            action_prediction.append(torch.argmax(probabilities, dim=1).cpu().numpy())
            confidence_values.append(torch.max(probabilities, dim=1).values.cpu().numpy())

            converter = getattr(model_engine, "_targets_to_price_parameters", None)
            if callable(converter):
                parameter_targets = converter(batch_actions, batch_prices)
            else:
                raise FinetuneDependencyError("engine.model._targets_to_price_parameters is unavailable.")
            parameter_masks = torch.stack(
                (
                    batch_masks[:, 0],
                    batch_masks[:, 0] & batch_masks[:, 1],
                    batch_masks[:, 0] & batch_masks[:, 2],
                ),
                dim=1,
            )
            parameter_prediction = output.get("price_parameters")
            if not isinstance(parameter_prediction, torch.Tensor) or parameter_prediction.shape != parameter_targets.shape:
                raise FinetuneValidationError("Autonomous model price head returned an incompatible shape.")
            if parameter_masks.any():
                price_errors.append(
                    torch.abs(parameter_prediction - parameter_targets)[parameter_masks].cpu().numpy()
                )

            outcome_probabilities = output.get("outcome_probability")
            if not isinstance(outcome_probabilities, torch.Tensor):
                raise FinetuneValidationError("Autonomous model did not return outcome probabilities.")
            if batch_outcome_mask.any():
                outcome_truth.append(batch_outcomes[batch_outcome_mask].cpu().numpy().astype(np.int64))
                outcome_prediction.append(
                    (outcome_probabilities.reshape(-1)[batch_outcome_mask] >= 0.5)
                    .long().cpu().numpy().astype(np.int64)
                )

    truth = np.concatenate(action_truth)
    predicted = np.concatenate(action_prediction)
    confidences = np.concatenate(confidence_values)
    errors = np.concatenate(price_errors) if price_errors else np.empty(0, dtype=np.float64)
    known_outcomes = np.concatenate(outcome_truth) if outcome_truth else np.empty(0, dtype=np.int64)
    predicted_outcomes = np.concatenate(outcome_prediction) if outcome_prediction else np.empty(0, dtype=np.int64)

    recalls = []
    action_counts: Dict[str, int] = {}
    for action_name, class_index in ACTION_TO_INDEX.items():
        class_mask = truth == class_index
        action_counts[action_name] = int(np.sum(class_mask))
        if np.any(class_mask):
            recalls.append(float(np.mean(predicted[class_mask] == class_index)))

    row_count = int(len(selected))
    return {
        "sample_count": row_count,
        "loss": float(sum(losses) / max(1, row_count)),
        "action_accuracy": float(np.mean(truth == predicted)),
        "macro_recall": float(np.mean(recalls)) if recalls else None,
        "action_counts": action_counts,
        "mean_confidence": float(np.mean(confidences)),
        "price_mae_atr": float(np.mean(errors)) if errors.size else None,
        "outcome_accuracy": float(np.mean(known_outcomes == predicted_outcomes)) if known_outcomes.size else None,
        "outcome_sample_count": int(known_outcomes.size),
    }


def _train_candidate(
    parent_model: Any,
    scaler: Any,
    new_dataset: Mapping[str, Any],
    new_normalized: Mapping[str, Any],
    parent_dataset: Mapping[str, Any],
    parent_normalized: Mapping[str, Any],
    config: FinetuneConfig,
) -> Tuple[Any, Dict[str, Any]]:
    """Fine-tune a copied multi-head model while preserving the approved parent."""
    new_features = np.asarray(new_normalized["features"], dtype=np.float32)
    new_train_indices = np.asarray(new_normalized["train_indices"], dtype=np.int64)
    validation_indices = np.asarray(new_normalized["validation_indices"], dtype=np.int64)
    if new_train_indices.size == 0 or validation_indices.size == 0:
        raise FinetuneValidationError("Incremental dataset requires non-empty training and validation splits.")

    parent_features = np.asarray(parent_normalized["features"], dtype=np.float32)
    parent_actions = np.asarray(parent_normalized["action_targets"], dtype=np.int64)
    replay_indices = _select_replay_indices(
        parent_actions,
        np.asarray(parent_normalized["train_indices"], dtype=np.int64),
        config.replay_samples_per_class,
        config.seed,
    )

    feature_names = tuple(str(item) for item in new_dataset.get("feature_names", ()))
    feature_schema = new_dataset.get("feature_schema")
    scaled_new = scaling_engine.apply_scaler(
        new_features[new_train_indices],
        scaler,
        feature_names=feature_names,
        feature_schema=feature_schema if isinstance(feature_schema, Mapping) else None,
    )

    train_parts = {
        "features": [scaled_new],
        "actions": [np.asarray(new_normalized["action_targets"], dtype=np.int64)[new_train_indices]],
        "prices": [np.asarray(new_normalized["price_targets"], dtype=np.float32)[new_train_indices]],
        "masks": [np.asarray(new_normalized["price_target_masks"], dtype=bool)[new_train_indices]],
        "weights": [np.asarray(new_normalized["sample_weights"], dtype=np.float32)[new_train_indices]],
        "outcomes": [np.asarray(new_normalized["outcome_targets"], dtype=np.float32)[new_train_indices]],
        "outcome_mask": [np.asarray(new_normalized["outcome_mask"], dtype=bool)[new_train_indices]],
    }

    if replay_indices.size:
        scaled_replay = scaling_engine.apply_scaler(
            parent_features[replay_indices],
            scaler,
            feature_names=feature_names,
            feature_schema=feature_schema if isinstance(feature_schema, Mapping) else None,
        )
        train_parts["features"].append(scaled_replay)
        train_parts["actions"].append(parent_actions[replay_indices])
        train_parts["prices"].append(np.asarray(parent_normalized["price_targets"], dtype=np.float32)[replay_indices])
        train_parts["masks"].append(np.asarray(parent_normalized["price_target_masks"], dtype=bool)[replay_indices])
        train_parts["weights"].append(np.asarray(parent_normalized["sample_weights"], dtype=np.float32)[replay_indices])
        train_parts["outcomes"].append(np.asarray(parent_normalized["outcome_targets"], dtype=np.float32)[replay_indices])
        train_parts["outcome_mask"].append(np.asarray(parent_normalized["outcome_mask"], dtype=bool)[replay_indices])

    train_x = np.concatenate(train_parts["features"], axis=0).astype(np.float32, copy=False)
    train_actions = np.concatenate(train_parts["actions"], axis=0).astype(np.int64, copy=False)
    train_prices = np.concatenate(train_parts["prices"], axis=0).astype(np.float32, copy=False)
    train_masks = np.concatenate(train_parts["masks"], axis=0).astype(np.bool_, copy=False)
    train_weights = np.concatenate(train_parts["weights"], axis=0).astype(np.float32, copy=False)
    train_outcomes = np.concatenate(train_parts["outcomes"], axis=0).astype(np.float32, copy=False)
    train_outcome_mask = np.concatenate(train_parts["outcome_mask"], axis=0).astype(np.bool_, copy=False)

    scaled_new_validation = scaling_engine.apply_scaler(
        new_features[validation_indices],
        scaler,
        feature_names=feature_names,
        feature_schema=feature_schema if isinstance(feature_schema, Mapping) else None,
    )
    baseline_metrics = _evaluate_multi_output(
        parent_model,
        scaled_new_validation,
        new_normalized,
        validation_indices,
        config,
    )

    parent_model = parent_model.cpu()
    candidate = copy.deepcopy(parent_model).cpu()
    backbone = getattr(candidate, "backbone", None)
    heads = [getattr(candidate, name, None) for name in ("action_head", "price_head", "outcome_head")]
    if not isinstance(backbone, nn.Module) or any(not isinstance(head, nn.Module) for head in heads):
        raise FinetuneValidationError("Parent model architecture is incompatible with autonomous multi-output fine-tuning.")

    _set_backbone_trainable(candidate, config.head_only_epochs == 0)
    head_parameters = [parameter for head in heads for parameter in head.parameters()]
    optimizer = torch.optim.AdamW(
        [
            {"params": list(backbone.parameters()), "lr": config.learning_rate * config.backbone_lr_multiplier},
            {"params": head_parameters, "lr": config.learning_rate},
        ],
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))

    tensor_dataset = TensorDataset(
        torch.from_numpy(train_x),
        torch.from_numpy(train_actions),
        torch.from_numpy(train_prices),
        torch.from_numpy(train_masks),
        torch.from_numpy(train_weights),
        torch.from_numpy(train_outcomes),
        torch.from_numpy(train_outcome_mask),
    )
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    loader = DataLoader(
        tensor_dataset,
        batch_size=max(1, min(config.batch_size, len(tensor_dataset))),
        shuffle=True,
        drop_last=False,
        generator=generator,
    )

    best_state = copy.deepcopy(candidate.state_dict())
    best_validation_loss = math.inf
    best_epoch = 0
    stale_epochs = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        if epoch == config.head_only_epochs + 1:
            _set_backbone_trainable(candidate, True)
        candidate.train()
        running_loss = 0.0
        seen_rows = 0
        action_loss_total = 0.0
        price_loss_total = 0.0
        outcome_loss_total = 0.0

        for batch in loader:
            batch_x = batch[0]
            targets = _target_mapping_from_batch(batch)
            optimizer.zero_grad(set_to_none=True)
            output = candidate(batch_x)
            loss, components = model_engine.compute_loss(
                output,
                targets,
                action_loss_weight=config.action_loss_weight,
                price_loss_weight=config.price_loss_weight,
                outcome_loss_weight=config.outcome_loss_weight,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite multi-output fine-tuning loss at epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(), config.max_gradient_norm)
            optimizer.step()

            row_count = int(batch_x.shape[0])
            running_loss += float(loss.detach().cpu().item()) * row_count
            action_loss_total += float(components.get("action_loss", 0.0)) * row_count
            price_loss_total += float(components.get("price_loss", 0.0)) * row_count
            outcome_loss_total += float(components.get("outcome_loss", 0.0)) * row_count
            seen_rows += row_count

        scheduler.step()
        validation_metrics = _evaluate_multi_output(
            candidate,
            scaled_new_validation,
            new_normalized,
            validation_indices,
            config,
        )
        validation_loss = float(validation_metrics["loss"])
        train_loss = running_loss / max(1, seen_rows)
        improved = validation_loss < best_validation_loss - config.min_delta
        if improved:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(candidate.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_action_loss": float(action_loss_total / max(1, seen_rows)),
            "train_price_loss": float(price_loss_total / max(1, seen_rows)),
            "train_outcome_loss": float(outcome_loss_total / max(1, seen_rows)),
            "validation_loss": validation_loss,
            "validation_action_accuracy": validation_metrics["action_accuracy"],
            "validation_price_mae_atr": validation_metrics["price_mae_atr"],
            "learning_rate_head": float(optimizer.param_groups[1]["lr"]),
            "learning_rate_backbone": float(optimizer.param_groups[0]["lr"]),
            "backbone_trainable": bool(any(parameter.requires_grad for parameter in backbone.parameters())),
        })
        if config.patience > 0 and stale_epochs >= config.patience:
            break

    if best_epoch == 0:
        raise FinetuneIntegrityError("Fine-tuning did not produce a valid candidate checkpoint.")
    candidate.load_state_dict(best_state, strict=True)
    candidate.eval()
    candidate_metrics = _evaluate_multi_output(
        candidate,
        scaled_new_validation,
        new_normalized,
        validation_indices,
        config,
    )

    baseline_loss = float(baseline_metrics["loss"])
    candidate_loss = float(candidate_metrics["loss"])
    tolerance_limit = baseline_loss + config.validation_loss_tolerance
    passed_guard = candidate_loss <= tolerance_limit
    replay_class_counts = {
        name: int(np.sum(parent_actions[replay_indices] == class_index)) if replay_indices.size else 0
        for name, class_index in ACTION_TO_INDEX.items()
    }
    summary = {
        "baseline_validation_combined_loss": baseline_loss,
        "candidate_validation_combined_loss": candidate_loss,
        "validation_loss_tolerance": float(config.validation_loss_tolerance),
        "validation_regression_limit": float(tolerance_limit),
        "validation_guard_passed": bool(passed_guard),
        "baseline_validation_metrics": baseline_metrics,
        "candidate_validation_metrics": candidate_metrics,
        "best_epoch": int(best_epoch),
        "epochs_completed": int(len(history)),
        "training_row_count": int(len(train_actions)),
        "new_training_row_count": int(len(new_train_indices)),
        "replay_row_count": int(len(replay_indices)),
        "replay_action_counts": replay_class_counts,
        "validation_row_count": int(len(validation_indices)),
        "epoch_history": history,
        "loss_weights": {
            "action": float(config.action_loss_weight),
            "price": float(config.price_loss_weight),
            "outcome": float(config.outcome_loss_weight),
        },
    }
    return candidate, summary


# ============================================================================
# IMMUTABLE RUN JOURNAL
# ============================================================================

def _journal_path(identity: Any, market: str) -> Path:
    """
    Return the isolated fine-tuning journal inside the exact
    customer/market RUNTIME directory.
    """

    identity_data = _identity_dict(identity)
    normalized_market = normalize_market(market)

    if identity_data["market"] != normalized_market:
        raise FinetuneValidationError(
            "Fine-tuning market does not match the TradingBot identity."
        )

    runtime_getter = getattr(
        memory_engine,
        "get_runtime_dir",
        None,
    )

    if not callable(runtime_getter):
        raise FinetuneDependencyError(
            "engine.memory.get_runtime_dir is unavailable."
        )

    runtime_root = Path(
        runtime_getter(identity)
    ).expanduser().resolve()

    identity_hash = _identity_lock_key(identity_data)

    return (
        runtime_root
        / "FINETUNE_RUNS"
        / identity_hash
        / "EVENTS.jsonl"
    )

def _append_event(
    identity: Any,
    market: str,
    *,
    run_id: str,
    event_type: str,
    status: str,
    config: Mapping[str, Any],
    details: Optional[Mapping[str, Any]] = None,
) -> Path:
    path = _journal_path(identity, market)
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "schema_version": MODULE_SCHEMA_VERSION,
        "run_id": run_id,
        "event_id": uuid.uuid4().hex,
        "event_type": str(event_type).upper(),
        "status": str(status).upper(),
        "timestamp": _utc_now(),
        "identity": _identity_dict(identity),
        "market": normalize_market(market),
        "target_schema": MODEL_TARGET_SCHEMA,
        "model_format_version": MODEL_FORMAT_VERSION,
        "config": _json_safe(dict(config)),
        "details": _json_safe(dict(details or {})),
    }
    encoded = (json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    descriptor = os.open(str(path), os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        written = os.write(descriptor, encoded)
        if written != len(encoded):
            raise OSError("Fine-tuning event write was incomplete.")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return path


def _read_events(identity: Any, market: str, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
    path = _journal_path(identity, market)
    if not path.is_file():
        return []
    expected_identity = _identity_dict(identity)
    results: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise FinetuneIntegrityError(f"Fine-tuning journal has invalid JSON at line {line_number}.") from error
            if not isinstance(record, Mapping) or record.get("identity") != expected_identity:
                raise FinetuneIntegrityError("Fine-tuning journal identity mismatch detected.")
            if run_id is None or str(record.get("run_id")) == str(run_id):
                results.append(dict(record))
    return results


def _register_run_manifest(
    *,
    identity: Any,
    run_id: str,
    payload: Mapping[str, Any],
    dependencies: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Persist an immutable fine-tuning run manifest inside RUNTIME.
    No separate VERSIONS entry is created for the fine-tuning run.
    """

    identity_data = _identity_dict(identity)

    safe_run_id = _safe_identifier(
        run_id,
        "run_id",
    )

    payload_data = _json_safe(dict(payload))

    if not isinstance(payload_data, Mapping):
        raise FinetuneValidationError(
            "Fine-tuning manifest payload must be a mapping."
        )

    dependency_data = _json_safe(list(dependencies))

    if not isinstance(dependency_data, list):
        raise FinetuneValidationError(
            "Fine-tuning manifest dependencies are invalid."
        )

    payload_bytes = json.dumps(
        payload_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    payload_hash = hashlib.sha256(
        payload_bytes
    ).hexdigest()

    metadata = {
        "run_status": str(
            payload_data.get("run_status", "UNKNOWN")
        ),
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "model_format_version": MODEL_FORMAT_VERSION,
        "parent_model_version_id": payload_data.get(
            "parent_model_version_id"
        ),
        "candidate_model_version_id": payload_data.get(
            "candidate_model_version_id"
        ),
    }

    record = {
        "schema_version": MODULE_SCHEMA_VERSION,
        "record_type": FINETUNE_RUN_ARTIFACT_TYPE,
        "run_id": safe_run_id,
        "identity": identity_data,
        "market": identity_data["market"],
        "created_at": _utc_now(),
        "metadata": metadata,
        "dependencies": dependency_data,
        "payload_sha256": payload_hash,
        "payload": dict(payload_data),
    }

    encoded = json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    directory = (
        _journal_path(
            identity,
            identity_data["market"],
        ).parent
        / "RUNS"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = directory / f"{safe_run_id}.json"

    temporary_path: Optional[Path] = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{safe_run_id}.",
            suffix=".tmp",
            dir=directory,
            delete=False,
        ) as handle:

            temporary_path = Path(handle.name)

            handle.write(encoded)
            handle.flush()

            os.fsync(handle.fileno())

        # Hard-link creation is atomic and does not overwrite
        # an existing immutable run manifest.

        os.link(
            temporary_path,
            destination,
        )

    except FileExistsError as error:

        raise FinetuneValidationError(
            f"Fine-tuning run manifest already exists: {safe_run_id}"
        ) from error

    finally:

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return {
        "version_id": safe_run_id,
        "run_id": safe_run_id,
        "artifact_type": FINETUNE_RUN_ARTIFACT_TYPE,
        "status": metadata["run_status"],
        "identity": identity_data,
        "artifact_uri": str(destination),
        "artifact_sha256": hashlib.sha256(encoded).hexdigest(),
        "payload_sha256": payload_hash,
        "dependencies": dependency_data,
        "metadata": metadata,
        "storage": "RUNTIME",
    }

# ============================================================================
# FINE-TUNING ORCHESTRATION
# ============================================================================

def finetune_model_version(
    market: str,
    parent_model_version_id: str,
    dataset_version_id: str,
    *,
    identity: Any,
    config: Optional[FinetuneConfig] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Fine-tune an approved parent model on a strictly later approved dataset.

    The parent checkpoint and scaler are loaded read-only. The child checkpoint
    is always stored as a new DRAFT version and is never approved by this module.
    """
    _require_dependencies()
    normalized_market = normalize_market(market)
    resolved_identity = _resolve_identity(normalized_market, identity=identity)
    identity_values = _identity_dict(resolved_identity)
    if identity_values["market"] != normalized_market:
        raise FinetuneValidationError("Requested market does not match the TradingBot identity.")

    parent_version = _safe_identifier(parent_model_version_id, "parent_model_version_id")
    new_dataset_version = _safe_identifier(dataset_version_id, "dataset_version_id")
    selected_config = config or FinetuneConfig()
    if isinstance(selected_config, Mapping):
        selected_config = FinetuneConfig(**dict(selected_config))
    if not isinstance(selected_config, FinetuneConfig):
        raise FinetuneValidationError("config must be a FinetuneConfig or mapping.")
    resolved_run_id = _safe_identifier(run_id or _generated_id("finetune"), "run_id")

    lock = _identity_lock(identity_values)
    if not lock.acquire(blocking=False):
        raise FinetuneInProgressError("Another fine-tuning run is active for this TradingBot.")

    started_at = _utc_now()
    started_recorded = False
    try:
        if _read_events(resolved_identity, normalized_market, resolved_run_id):
            raise FinetuneValidationError("run_id has already been used for this TradingBot.")
        _append_event(
            resolved_identity,
            normalized_market,
            run_id=resolved_run_id,
            event_type="STARTED",
            status="RUNNING",
            config=selected_config.to_dict(),
            details={
                "parent_model_version_id": parent_version,
                "dataset_version_id": new_dataset_version,
            },
        )
        started_recorded = True

        registry = versions_engine.get_default_registry()
        parent_record = registry.get_version("model", parent_version, identity=resolved_identity)
        if _version_status(parent_record) != "APPROVED":
            raise FinetuneValidationError("Only an APPROVED parent model can be fine-tuned.")
        parent_metadata = getattr(parent_record, "metadata", {})
        if not isinstance(parent_metadata, Mapping) or str(parent_metadata.get("model_target_schema", "")).upper() != MODEL_TARGET_SCHEMA:
            raise FinetuneValidationError(
                "Only an APPROVED autonomous multi-output model can be fine-tuned. "
                "Legacy TP_BEFORE_SL binary checkpoints must be retrained first."
            )
        if int(parent_metadata.get("model_format_version", -1)) != MODEL_FORMAT_VERSION:
            raise FinetuneValidationError("Approved parent model uses an incompatible model format version.")
        parent_verification = registry.verify_artifact("model", parent_version, identity=resolved_identity)
        if not parent_verification.get("valid"):
            raise FinetuneIntegrityError("Parent model checkpoint failed its integrity check.")

        new_dataset_record = registry.get_version("dataset", new_dataset_version, identity=resolved_identity)
        if _version_status(new_dataset_record) != "APPROVED":
            raise FinetuneValidationError("Incremental dataset must be APPROVED before fine-tuning.")
        new_dataset_verification = registry.verify_artifact("dataset", new_dataset_version, identity=resolved_identity)
        if not new_dataset_verification.get("valid"):
            raise FinetuneIntegrityError("Incremental dataset failed its integrity check.")

        parent_model, parent_scaler, parent_checkpoint = memory_engine.load_model(
            normalized_market,
            identity=resolved_identity,
            version_id=parent_version,
            require_approved=True,
        )
        if parent_checkpoint.get("identity") != identity_values:
            raise FinetuneValidationError("Parent checkpoint identity does not match the requested TradingBot.")
        parent_summary = parent_checkpoint.get("training_summary", {})
        if not isinstance(parent_summary, Mapping) or str(parent_summary.get("model_target_schema", "")).upper() != MODEL_TARGET_SCHEMA:
            raise FinetuneValidationError("Parent checkpoint training summary has an incompatible autonomous target schema.")
        if int(parent_summary.get("model_format_version", -1)) != MODEL_FORMAT_VERSION:
            raise FinetuneValidationError("Parent checkpoint training summary has an incompatible model format version.")
        if not parent_checkpoint.get("dataset_version_id") or not parent_checkpoint.get("scaler_version_id"):
            raise FinetuneValidationError("Parent checkpoint must reference immutable dataset and scaler versions.")
        parent_dataset_version = str(parent_checkpoint["dataset_version_id"])
        parent_scaler_version = str(parent_checkpoint["scaler_version_id"])
        if parent_dataset_version == new_dataset_version:
            raise FinetuneValidationError("Incremental dataset must be a new version, not the parent's training dataset.")

        parent_dataset_record = registry.get_version("dataset", parent_dataset_version, identity=resolved_identity)
        parent_scaler_record = registry.get_version("scaler", parent_scaler_version, identity=resolved_identity)
        if _version_status(parent_dataset_record) != "APPROVED" or _version_status(parent_scaler_record) != "APPROVED":
            raise FinetuneValidationError("Parent model dataset and scaler dependencies must both be APPROVED.")
        parent_dataset_verification = registry.verify_artifact("dataset", parent_dataset_version, identity=resolved_identity)
        parent_scaler_verification = registry.verify_artifact("scaler", parent_scaler_version, identity=resolved_identity)
        if not parent_dataset_verification.get("valid") or not parent_scaler_verification.get("valid"):
            raise FinetuneIntegrityError("Parent dataset or scaler failed its integrity check.")

        parent_dataset = memory_engine.load_training_dataset(
            parent_dataset_version,
            identity=resolved_identity,
            require_approved=True,
        )
        new_dataset = memory_engine.load_training_dataset(
            new_dataset_version,
            identity=resolved_identity,
            require_approved=True,
        )
        _validate_dataset_identity(parent_dataset, identity_values, "Parent")
        _validate_dataset_identity(new_dataset, identity_values, "Incremental")
        parent_normalized = _normalise_dataset(parent_dataset, label="Parent")
        new_normalized = _normalise_dataset(new_dataset, label="Incremental")
        feature_contract = _validate_feature_contract(parent_dataset, new_dataset, parent_scaler, parent_model)
        chronology = _validate_incremental_chronology(
            parent_dataset,
            new_dataset,
            parent_normalized,
            new_normalized,
        )
        scaler_metadata = getattr(parent_scaler, "to_dict", lambda: {})()
        if not isinstance(scaler_metadata, Mapping):
            raise FinetuneIntegrityError("Parent scaler does not expose its immutable fit metadata.")
        scaler_dataset_id = scaler_metadata.get("fit_dataset_id")
        scaler_fit_indices_hash = scaler_metadata.get("fit_indices_hash")
        scaler_fit_count = int(scaler_metadata.get("fit_sample_count", 0))
        scaler_fit_scope = str(scaler_metadata.get("fit_scope", "")).upper()
        parent_train_indices = np.asarray(parent_normalized["train_indices"], dtype=np.int64)
        expected_fit_indices_hash = str(
            parent_summary.get("scaler_fit_indices_hash")
            or _sha256_indices(parent_train_indices.tolist())
        )
        expected_scaler_dataset_id = str(
            parent_summary.get("scaler_fit_dataset_id")
            or parent_dataset.get("dataset_id")
            or ""
        )
        expected_scaler_fit_count = int(
            parent_summary.get("scaler_fit_sample_count")
            or len(parent_train_indices)
        )
        if not scaler_dataset_id or str(scaler_dataset_id) != expected_scaler_dataset_id:
            raise FinetuneIntegrityError("Parent scaler fit-dataset provenance does not match its recorded training lineage.")
        if not scaler_fit_indices_hash or str(scaler_fit_indices_hash) != expected_fit_indices_hash:
            raise FinetuneIntegrityError("Parent scaler fit-index hash does not match its recorded training lineage.")
        if scaler_fit_count != expected_scaler_fit_count:
            raise FinetuneIntegrityError("Parent scaler fit sample count does not match its recorded training lineage.")
        if scaler_fit_scope != "TRAIN_SPLIT_ONLY":
            raise FinetuneIntegrityError("Parent scaler was not fitted exclusively on training rows.")

        torch.manual_seed(selected_config.seed)
        np.random.seed(selected_config.seed)
        candidate_model, fine_tune_summary = _train_candidate(
            parent_model,
            parent_scaler,
            new_dataset,
            new_normalized,
            parent_dataset,
            parent_normalized,
            selected_config,
        )

        base_result = {
            "schema_version": MODULE_SCHEMA_VERSION,
            "run_id": resolved_run_id,
            "identity": identity_values,
            "market": normalized_market,
            "target_schema": MODEL_TARGET_SCHEMA,
            "model_format_version": MODEL_FORMAT_VERSION,
            "started_at": started_at,
            "completed_at": _utc_now(),
            "parent_model_version_id": parent_version,
            "parent_dataset_version_id": parent_dataset_version,
            "parent_scaler_version_id": parent_scaler_version,
            "incremental_dataset_version_id": new_dataset_version,
            "config": selected_config.to_dict(),
            "feature_contract": feature_contract,
            "chronology": chronology,
            "scaler_reuse": {
                "scaler_version_id": parent_scaler_version,
                "fit_scope": getattr(parent_scaler, "fit_scope", None),
                "fit_dataset_id": getattr(parent_scaler, "fit_dataset_id", None),
                "fit_indices_hash": scaler_fit_indices_hash,
                "scaler_refitted": False,
            },
            "dependency_integrity": {
                "parent_model": parent_verification,
                "parent_dataset": parent_dataset_verification,
                "parent_scaler": parent_scaler_verification,
                "incremental_dataset": new_dataset_verification,
            },
            "fine_tuning": fine_tune_summary,
        }

        if not fine_tune_summary["validation_guard_passed"]:
            base_result.update(
                {
                    "run_status": "REJECTED_VALIDATION_REGRESSION",
                    "candidate_model_version_id": None,
                    "candidate_model_status": None,
                    "approval_status": "NOT_APPROVED",
                    "rejection_reason": "Fine-tuned validation log-loss exceeded the parent-model regression tolerance.",
                }
            )
            completed = _utc_now()
            base_result["completed_at"] = completed
            _append_event(
                resolved_identity,
                normalized_market,
                run_id=resolved_run_id,
                event_type="REJECTED",
                status="REJECTED_VALIDATION_REGRESSION",
                config=selected_config.to_dict(),
                details={
                    "parent_model_version_id": parent_version,
                    "dataset_version_id": new_dataset_version,
                    "fine_tuning": fine_tune_summary,
                },
            )
            manifest = _register_run_manifest(
                identity=resolved_identity,
                run_id=resolved_run_id,
                payload=base_result,
                dependencies=[
                    {"artifact_type": "model", "version_id": parent_version},
                    {"artifact_type": "dataset", "version_id": new_dataset_version},
                    {"artifact_type": "scaler", "version_id": parent_scaler_version},
                ],
            )
            base_result["finetune_run_version"] = manifest
            return base_result

        candidate_version_id = _generated_id("model_finetune")

        confidence_threshold = float(
            parent_checkpoint.get(
                "confidence_threshold",
                parent_summary.get(
                    "confidence_threshold",
                    getattr(model_engine, "DEFAULT_ACTION_CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD),
                ),
            )
        )
        if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
            raise FinetuneIntegrityError("Parent model confidence threshold is invalid.")

        training_summary = {
            "model_format_version": MODEL_FORMAT_VERSION,
            "model_target_schema": MODEL_TARGET_SCHEMA,
            "dataset_target": DATASET_TARGET_NAME,
            "action_classes": list(ACTION_CLASSES),
            "action_to_index": dict(ACTION_TO_INDEX),
            "price_target_fields": list(PRICE_TARGET_FIELDS),
            "price_target_units": getattr(model_engine, "PRICE_TARGET_UNITS", "ATR_OFFSETS_FROM_LAST_CLOSED_CLOSE"),
            "price_parameterization": getattr(model_engine, "PRICE_PARAMETERIZATION", None),
            "outcome_target": getattr(model_engine, "OUTCOME_TARGET_NAME", None),
            "dataset_version_id": new_dataset_version,
            "scaler_version_id": parent_scaler_version,
            "scaler_fit_dataset_id": str(scaler_dataset_id),
            "scaler_fit_indices_hash": str(scaler_fit_indices_hash),
            "scaler_fit_sample_count": int(scaler_fit_count),
            "scaler_fit_scope": scaler_fit_scope,
            "scaler_refitted": False,
            "feature_schema_hash": feature_contract["feature_schema_hash"],
            "feature_names": feature_contract["feature_names"],
            "feature_order": feature_contract["feature_names"],
            "feature_schema": dict(new_dataset.get("feature_schema", {})),
            "input_features": feature_contract["feature_count"],
            "input_size": feature_contract["feature_count"],
            "hidden_sizes": list(getattr(candidate_model, "hidden_sizes", ())),
            "confidence_threshold": confidence_threshold,
            "classification_threshold": confidence_threshold,
            "inference_contract_version": 2,
            "parent_model_version_id": parent_version,
            "model_version_id": candidate_version_id,
            "fine_tune_run_id": resolved_run_id,
            "fine_tune_config": selected_config.to_dict(),
            "fine_tune_summary": fine_tune_summary,
            "chronology": chronology,
            "selection_metric": "INCREMENTAL_VALIDATION_COMBINED_LOSS",
            "fine_tune_selection_metric": "INCREMENTAL_VALIDATION_COMBINED_LOSS",
            "validation_available": True,
            "validation_metrics": fine_tune_summary.get("candidate_validation_metrics"),
            "test_metrics": None,
            "calibration_status": "NOT_CALIBRATED",
            "production_ready": False,
            "trained_at": _utc_now(),
        }
        
        candidate_path = memory_engine.save_model(
            normalized_market,
            candidate_model,
            parent_scaler,
            training_summary,
            identity=resolved_identity,
            version_id=candidate_version_id,
            dependencies=[{"artifact_type": "model", "version_id": parent_version}],
            register_version=True,
            scaler_version_id=parent_scaler_version,
            dataset_version_id=new_dataset_version,
            metadata={
                "model_target_schema": MODEL_TARGET_SCHEMA,
                "model_format_version": MODEL_FORMAT_VERSION,
                "feature_schema_hash": feature_contract["feature_schema_hash"],
                "action_classes": list(ACTION_CLASSES),
                "price_target_fields": list(PRICE_TARGET_FIELDS),
                "parent_model_version_id": parent_version,
                "fine_tune_run_id": resolved_run_id,
                "fine_tuned": True,
            },
        )
        candidate_record = registry.get_version("model", candidate_version_id, identity=resolved_identity)
        if _version_status(candidate_record) != "DRAFT":
            raise FinetuneIntegrityError("New fine-tuned checkpoint did not remain in DRAFT state.")
        candidate_verification = registry.verify_artifact("model", candidate_version_id, identity=resolved_identity)
        if not candidate_verification.get("valid"):
            raise FinetuneIntegrityError("New fine-tuned checkpoint failed its registered integrity check.")

        base_result.update(
            {
                "run_status": "COMPLETED",
                "candidate_model_version_id": candidate_version_id,
                "candidate_model_status": "DRAFT",
                "candidate_model_path": str(candidate_path),
                "candidate_model_integrity": candidate_verification,
                "approval_status": "NOT_APPROVED",
                "evaluation_required": True,
                "historical_test_required": True,
                "parent_model_unchanged": True,
                "candidate_dataset_version_id": new_dataset_version,
                "candidate_scaler_version_id": parent_scaler_version,
            }
        )
        completed = _utc_now()
        base_result["completed_at"] = completed
        _append_event(
            resolved_identity,
            normalized_market,
            run_id=resolved_run_id,
            event_type="COMPLETED",
            status="COMPLETED",
            config=selected_config.to_dict(),
            details={
                "parent_model_version_id": parent_version,
                "candidate_model_version_id": candidate_version_id,
                "dataset_version_id": new_dataset_version,
                "scaler_version_id": parent_scaler_version,
                "fine_tuning": fine_tune_summary,
            },
        )
        dependencies = [
            {"artifact_type": "model", "version_id": parent_version},
            {"artifact_type": "dataset", "version_id": new_dataset_version},
            {"artifact_type": "scaler", "version_id": parent_scaler_version},
            {"artifact_type": "model", "version_id": candidate_version_id},
        ]
        base_result["finetune_run_version"] = _register_run_manifest(
            identity=resolved_identity,
            run_id=resolved_run_id,
            payload=base_result,
            dependencies=dependencies,
        )
        return base_result

    except Exception as error:
        if started_recorded:
            failure_payload = {
                "schema_version": MODULE_SCHEMA_VERSION,
                "run_id": resolved_run_id,
                "run_status": "FAILED",
                "identity": identity_values,
                "market": normalized_market,
                "target_schema": MODEL_TARGET_SCHEMA,
                "model_format_version": MODEL_FORMAT_VERSION,
                "started_at": started_at,
                "completed_at": _utc_now(),
                "parent_model_version_id": parent_version,
                "incremental_dataset_version_id": new_dataset_version,
                "config": selected_config.to_dict(),
                "failure": {
                    "error_type": type(error).__name__,
                    "error_message": str(error)[:2000],
                },
            }
            try:
                _append_event(
                    resolved_identity,
                    normalized_market,
                    run_id=resolved_run_id,
                    event_type="FAILED",
                    status="FAILED",
                    config=selected_config.to_dict(),
                    details=failure_payload["failure"],
                )
                _register_run_manifest(
                    identity=resolved_identity,
                    run_id=resolved_run_id,
                    payload=failure_payload,
                    dependencies=[{"artifact_type": "model", "version_id": parent_version}],
                )
            except Exception:
                pass
        raise
    finally:
        lock.release()


# ============================================================================
# RUN DISCOVERY
# ============================================================================

def list_finetuning_runs(
    *,
    identity: Any,
    market: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """List append-only fine-tuning events for one TradingBot."""
    _require_dependencies()
    identity_values = _identity_dict(identity)
    normalized_market = normalize_market(market or identity_values["market"])
    if identity_values["market"] != normalized_market:
        raise FinetuneValidationError("Requested market does not match the supplied identity.")
    events = _read_events(identity, normalized_market)
    latest_by_run: Dict[str, Dict[str, Any]] = {}
    for event in events:
        latest_by_run[str(event["run_id"])] = event
    output = list(latest_by_run.values())
    output.sort(key=lambda item: str(item.get("timestamp", "")), reverse=True)
    if limit is not None:
        if isinstance(limit, bool) or int(limit) < 0:
            raise FinetuneValidationError("limit must be a non-negative integer or None.")
        output = output[: int(limit)]
    return output


def get_finetuning_run(
    run_id: str,
    *,
    identity: Any,
    market: Optional[str] = None,
) -> Dict[str, Any]:
    """Return all lifecycle events for one fine-tuning run."""
    _require_dependencies()
    safe_run_id = _safe_identifier(run_id, "run_id")
    identity_values = _identity_dict(identity)
    normalized_market = normalize_market(market or identity_values["market"])
    if identity_values["market"] != normalized_market:
        raise FinetuneValidationError("Requested market does not match the supplied identity.")
    events = _read_events(identity, normalized_market, safe_run_id)
    if not events:
        raise FileNotFoundError(f"Fine-tuning run {safe_run_id!r} was not found.")
    return {
        "run_id": safe_run_id,
        "identity": identity_values,
        "market": normalized_market,
        "events": events,
        "latest_status": events[-1].get("status"),
    }


def run_finetuning(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Compatibility alias for the versioned fine-tuning entry point."""
    return finetune_model_version(*args, **kwargs)


def run_finetune(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Compatibility alias for the versioned fine-tuning entry point."""
    return finetune_model_version(*args, **kwargs)


# ============================================================================
# PUBLIC EXPORTS
# ============================================================================

__all__ = [
    "MODULE_SCHEMA_VERSION",
    "MODEL_FORMAT_VERSION",
    "MODEL_TARGET_SCHEMA",
    "DATASET_TARGET_NAME",
    "ACTION_CLASSES",
    "ACTION_TO_INDEX",
    "PRICE_TARGET_FIELDS",
    "FinetuneError",
    "FinetuneValidationError",
    "FinetuneDependencyError",
    "FinetuneIntegrityError",
    "FinetuneInProgressError",
    "FinetuneConfig",
    "finetune_model_version",
    "run_finetuning",
    "run_finetune",
    "list_finetuning_runs",
    "get_finetuning_run",
]
