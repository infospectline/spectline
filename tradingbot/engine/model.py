"""Autonomous multi-output trading model for Spectline."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import argparse
import copy
import hashlib
import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================================
# MODULE DEPENDENCIES
# ============================================================================

try:
    from . import dataset as dataset_engine
    from . import memory as memory_engine
    from . import scaling as scaling_engine
    from . import settings as settings_engine
except ImportError:
    try:
        from engine import dataset as dataset_engine
        from engine import memory as memory_engine
        from engine import scaling as scaling_engine
        from engine import settings as settings_engine
    except ImportError:
        dataset_engine = None
        memory_engine = None
        scaling_engine = None
        settings_engine = None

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
# MODEL CONFIGURATION
# ============================================================================

MODEL_FORMAT_VERSION = 5
MODEL_TARGET_SCHEMA = "AUTONOMOUS_ACTION_ENTRY_SL_TP_V1"
DATASET_TARGET_NAME = MODEL_TARGET_SCHEMA
COMBINED_FEATURE_SCHEMA_KIND = "MARKET_PRICE_ACTION_USER_PROFILE_POINT_IN_TIME"
USER_PROFILE_CUTOFF_POLICY = "PRIOR_TRADES_STRICTLY_BEFORE_DECISION_TIME"
USER_PROFILE_FEATURE_SCOPE = "PREFERENCES_ONLY_PERFORMANCE_REMAINS_SEPARATE"

ACTION_CLASSES = ("WAIT", "BUY", "SELL")
ACTION_TO_INDEX = {name: index for index, name in enumerate(ACTION_CLASSES)}
INDEX_TO_ACTION = {index: name for name, index in ACTION_TO_INDEX.items()}
PRICE_TARGET_FIELDS = ("entry", "stop_loss", "take_profit")
PRICE_TARGET_UNITS = "ATR_OFFSETS_FROM_LAST_CLOSED_CLOSE"
PRICE_PARAMETERIZATION = "ENTRY_OFFSET_AND_POSITIVE_SL_TP_DISTANCES_ATR"
OUTCOME_TARGET_NAME = "TP_BEFORE_SL_AUXILIARY"

DEFAULT_HIDDEN_SIZES = (256, 128, 64)
DEFAULT_DROPOUT_1 = 0.10
DEFAULT_DROPOUT_2 = 0.08
DEFAULT_ACTION_CONFIDENCE_THRESHOLD = 0.50
DEFAULT_CLASSIFICATION_THRESHOLD = DEFAULT_ACTION_CONFIDENCE_THRESHOLD
DEFAULT_EARLY_STOPPING_PATIENCE = 12
DEFAULT_MIN_DELTA = 1e-4
DEFAULT_SCALING_METHOD = "standard"
DEFAULT_ACTION_LOSS_WEIGHT = 1.0
DEFAULT_PRICE_LOSS_WEIGHT = 1.0
DEFAULT_OUTCOME_LOSS_WEIGHT = 0.15
MIN_PRICE_DISTANCE_ATR = 1e-4
MAX_GRADIENT_NORM = 1.0

if settings_engine is not None:
    DEFAULT_EPOCHS = int(getattr(settings_engine, "DEFAULT_EPOCHS", 80))
    DEFAULT_BATCH_SIZE = int(getattr(settings_engine, "DEFAULT_BATCH_SIZE", 64))
    DEFAULT_LEARNING_RATE = float(getattr(settings_engine, "DEFAULT_LEARNING_RATE", 1e-3))
    DEFAULT_WEIGHT_DECAY = float(getattr(settings_engine, "DEFAULT_WEIGHT_DECAY", 1e-5))
    SEED = int(getattr(settings_engine, "SEED", 42))
    SUPPORTED_TIMEFRAMES = tuple(getattr(settings_engine, "SUPPORTED_TIMEFRAMES", ()))
else:
    DEFAULT_EPOCHS = 80
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_WEIGHT_DECAY = 1e-5
    SEED = 42
    SUPPORTED_TIMEFRAMES = ("M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1")

# Prefer NVIDIA CUDA automatically when the installed PyTorch build supports it.
DEFAULT_TRAIN_DEVICE = str(
    getattr(settings_engine, "TRAIN_DEVICE", "auto") if settings_engine is not None else "auto"
).strip().lower() or "auto"


# ============================================================================
# ERRORS
# ============================================================================

class ModelError(RuntimeError):
    """Base exception for autonomous model operations."""


class ModelValidationError(ModelError, ValueError):
    """Raised when model inputs or training data violate the model contract."""


class ModelDependencyError(ModelError, ImportError):
    """Raised when a required engine dependency is unavailable."""


class ModelSchemaError(ModelError):
    """Raised when a model, dataset or scaler schema is incompatible."""


# ============================================================================
# REPRODUCIBILITY AND NUMERICAL HELPERS
# ============================================================================

def set_seed(seed: int = SEED) -> None:
    """Set random seeds for reproducible model training."""
    normalized = int(seed)
    np.random.seed(normalized)
    torch.manual_seed(normalized)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(normalized)


def _resolve_training_device(requested: Optional[str] = None) -> torch.device:
    """Select CUDA automatically when available, otherwise use the CPU."""
    raw_value = DEFAULT_TRAIN_DEVICE if requested is None else requested
    normalized = str(raw_value or "auto").strip().lower()

    if normalized in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        selected = torch.device(normalized)
    except (TypeError, RuntimeError) as error:
        raise ModelValidationError(
            "TRAIN_DEVICE must be 'auto', 'cpu', 'cuda' or a CUDA device such as 'cuda:0'."
        ) from error

    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise ModelDependencyError(
                "CUDA was explicitly requested, but CUDA is unavailable. Install a CUDA-enabled "
                "PyTorch build and a compatible NVIDIA driver, or set TRAIN_DEVICE='auto'."
            )
        device_index = torch.cuda.current_device() if selected.index is None else int(selected.index)
        if device_index < 0 or device_index >= torch.cuda.device_count():
            raise ModelValidationError(
                f"Requested CUDA device index {device_index} is not available."
            )
        return torch.device("cuda", device_index)

    if selected.type != "cpu":
        raise ModelValidationError(
            "Only CPU and NVIDIA CUDA devices are supported by the training pipeline."
        )
    return selected


def _training_device_metadata(device: torch.device) -> Dict[str, Any]:
    """Return JSON-safe information about the selected training device."""
    result: Dict[str, Any] = {
        "training_device": str(device),
        "training_device_type": device.type,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": None,
        "gpu_total_memory_bytes": None,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        result["gpu_name"] = str(properties.name)
        result["gpu_total_memory_bytes"] = int(properties.total_memory)
    return result


def _state_dict_to_cpu(model: nn.Module) -> Dict[str, Tensor]:
    """Keep the best checkpoint snapshot in system RAM, not in GPU memory."""
    return {
        name: tensor.detach().to(device="cpu").contiguous().clone()
        for name, tensor in model.state_dict().items()
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite_float(value: Any, name: str, *, minimum: Optional[float] = None) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ModelValidationError(f"{name} must be a finite number.") from error
    if not math.isfinite(result):
        raise ModelValidationError(f"{name} must be a finite number.")
    if minimum is not None and result < minimum:
        raise ModelValidationError(f"{name} must be at least {minimum}.")
    return result


def _finite_matrix(values: Any, name: str) -> np.ndarray:
    try:
        matrix = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ModelValidationError(f"{name} must be a numeric matrix.") from error
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ModelValidationError(f"{name} must be a non-empty two-dimensional matrix.")
    if not np.all(np.isfinite(matrix)):
        raise ModelValidationError(f"{name} contains NaN or infinite values.")
    return matrix


def _safe_index_list(values: Any, name: str, sample_count: int) -> list[int]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ModelValidationError(f"Dataset split '{name}' must be a sequence of indices.")
    result: list[int] = []
    for value in values:
        if isinstance(value, bool):
            raise ModelValidationError(f"Dataset split '{name}' contains a boolean index.")
        try:
            numeric = float(value)
            if not math.isfinite(numeric) or not numeric.is_integer():
                raise ValueError("Index is not an integer.")
            index = int(numeric)
        except (TypeError, ValueError, OverflowError) as error:
            raise ModelValidationError(f"Dataset split '{name}' contains an invalid index.") from error
        if index < 0 or index >= sample_count:
            raise ModelValidationError(f"Dataset split '{name}' contains an out-of-range index.")
        result.append(index)
    if len(result) != len(set(result)):
        raise ModelValidationError(f"Dataset split '{name}' contains duplicate indices.")
    return result


def _feature_schema_hash(feature_names: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(str(item) for item in feature_names).encode("utf-8")).hexdigest()


# ============================================================================
# PRICE ACTION AND USER PROFILE METADATA
# ============================================================================

def _json_safe_copy(value: Any, name: str) -> Any:
    """Return a detached JSON-compatible copy of checkpoint metadata."""
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return json.loads(encoded)
    except (TypeError, ValueError, OverflowError) as error:
        raise ModelSchemaError(f"{name} must contain finite JSON-compatible values.") from error


def _canonical_json_hash(value: Any) -> str:
    """Calculate the canonical SHA-256 used by the Price Action dataset contract."""
    payload = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_price_action_contract(
    dataset: Mapping[str, Any],
    feature_schema: Mapping[str, Any],
    feature_names: Sequence[str],
) -> Dict[str, Any]:
    """Validate the combined market, Price Action and user-profile schema."""
    schema_kind = str(feature_schema.get("kind", "")).strip().upper()
    if schema_kind != COMBINED_FEATURE_SCHEMA_KIND:
        raise ModelSchemaError(
            "Autonomous training requires the combined market/Price Action/user-profile feature schema."
        )

    raw_contract = feature_schema.get("price_action")
    if not isinstance(raw_contract, Mapping):
        raise ModelSchemaError("The combined feature schema is missing its Price Action contract.")
    contract = _json_safe_copy(dict(raw_contract), "Price Action contract")
    dictionary = contract.get("dictionary")
    parameters = contract.get("parameters")
    if not isinstance(dictionary, Mapping) or not isinstance(parameters, Mapping):
        raise ModelSchemaError("The Price Action contract must contain a dictionary and parameters.")

    dictionary_version = str(dictionary.get("version", "")).strip()
    try:
        dictionary_schema_version = int(dictionary.get("schema_version", 0))
    except (TypeError, ValueError, OverflowError) as error:
        raise ModelSchemaError("Price Action dictionary schema_version is invalid.") from error
    if not dictionary_version or dictionary_schema_version <= 0:
        raise ModelSchemaError("Price Action dictionary version metadata is missing.")
    if dictionary.get("numeric_only") is not True:
        raise ModelSchemaError("Price Action dictionary must declare numeric_only=true.")
    if dictionary.get("patterns_are_trade_signals") is not False:
        raise ModelSchemaError("Price Action patterns must remain descriptive, not trade signals.")
    if dictionary.get("causal_only") is not True:
        raise ModelSchemaError("Price Action dictionary must declare causal_only=true.")

    contract_hash = _canonical_json_hash(contract)
    declared_contract_hash = str(
        feature_schema.get("price_action_contract_sha256")
        or dataset.get("price_action_contract_sha256")
        or ""
    ).strip().lower()
    dataset_contract_hash = str(dataset.get("price_action_contract_sha256", "")).strip().lower()
    if declared_contract_hash != contract_hash:
        raise ModelSchemaError("Price Action contract SHA-256 does not match the stored dictionary and parameters.")
    if dataset_contract_hash and dataset_contract_hash != contract_hash:
        raise ModelSchemaError("Dataset and feature schema use different Price Action contracts.")

    components = feature_schema.get("components")
    if not isinstance(components, Mapping):
        raise ModelSchemaError("Combined feature schema is missing its component definitions.")
    price_component = components.get("price_action")
    profile_component = components.get("user_profile")
    if not isinstance(price_component, Mapping) or not isinstance(profile_component, Mapping):
        raise ModelSchemaError("Combined feature schema is missing Price Action or user-profile components.")
    if int(price_component.get("schema_version", -1)) != dictionary_schema_version:
        raise ModelSchemaError("Price Action component and dictionary schema versions do not match.")
    if profile_component.get("performance_in_features") is not False:
        raise ModelSchemaError("User-profile performance outcomes must remain outside model input features.")

    timeframe_order = feature_schema.get("timeframe_order", ())
    if not isinstance(timeframe_order, Sequence) or isinstance(timeframe_order, (str, bytes)) or not timeframe_order:
        raise ModelSchemaError("Combined feature schema must declare its timeframe order.")
    normalized_timeframes = [str(item).strip().upper() for item in timeframe_order]
    if any(not item for item in normalized_timeframes) or len(set(normalized_timeframes)) != len(normalized_timeframes):
        raise ModelSchemaError("Combined feature schema timeframe order is invalid.")

    declared_pa_names = contract.get("feature_names", ())
    declared_profile_names = contract.get("user_profile_feature_names", ())
    if not isinstance(declared_pa_names, Sequence) or isinstance(declared_pa_names, (str, bytes)):
        raise ModelSchemaError("Price Action feature_names must be a sequence.")
    if not isinstance(declared_profile_names, Sequence) or isinstance(declared_profile_names, (str, bytes)):
        raise ModelSchemaError("User-profile feature_names must be a sequence.")
    pa_names = tuple(str(item).strip() for item in declared_pa_names)
    profile_names = tuple(str(item).strip() for item in declared_profile_names)
    if not pa_names or any(not item for item in pa_names) or len(pa_names) != len(set(pa_names)):
        raise ModelSchemaError("Price Action feature names are empty or duplicated.")
    if not profile_names or any(not item for item in profile_names) or len(profile_names) != len(set(profile_names)):
        raise ModelSchemaError("User-profile feature names are empty or duplicated.")

    ordered_names = tuple(str(item) for item in feature_names)
    pa_input_names = tuple(name for name in ordered_names if name.startswith("price_action."))
    profile_input_names = tuple(name for name in ordered_names if name.startswith("user_profile."))
    profile_value_names = tuple(name for name in profile_input_names if not name.endswith(".valid"))
    profile_mask_names = tuple(name for name in profile_input_names if name.endswith(".valid"))
    expected_profile_values = tuple(f"user_profile.{name}" for name in profile_names)
    expected_profile_masks = tuple(f"user_profile.{name}.valid" for name in profile_names)

    if len(pa_input_names) != int(price_component.get("feature_count", -1)):
        raise ModelSchemaError("Price Action input feature count does not match its component schema.")
    if tuple(name for name in profile_value_names) != expected_profile_values:
        raise ModelSchemaError("User-profile value feature order does not match its dictionary.")
    if tuple(name for name in profile_mask_names) != expected_profile_masks:
        raise ModelSchemaError("User-profile validity-mask order does not match its dictionary.")
    if len(profile_input_names) != int(profile_component.get("feature_count", -1)):
        raise ModelSchemaError("User-profile input feature count does not match its component schema.")

    profile_scope = str(profile_component.get("scope", "")).strip().upper()
    if profile_scope != "PREFERENCES_FROM_PRIOR_MANUAL_TRADES":
        raise ModelSchemaError("User-profile scope must be based on prior manual trades.")

    return {
        "price_action_contract": contract,
        "price_action_dictionary": _json_safe_copy(dict(dictionary), "Price Action dictionary"),
        "price_action_dictionary_version": dictionary_version,
        "price_action_schema_version": dictionary_schema_version,
        "price_action_contract_sha256": contract_hash,
        "price_action_parameters": _json_safe_copy(dict(parameters), "Price Action parameters"),
        "price_action_feature_names": list(pa_names),
        "price_action_input_feature_names": list(pa_input_names),
        "price_action_input_feature_count": len(pa_input_names),
        "timeframe_order": normalized_timeframes,
        "user_profile_feature_names": list(profile_names),
        "user_profile_value_feature_names": list(profile_value_names),
        "user_profile_mask_feature_names": list(profile_mask_names),
        "user_profile_feature_count": len(profile_input_names),
        "user_profile_scope": profile_scope,
        "user_profile_performance_in_features": False,
    }


def _build_user_profile_snapshot(
    features: np.ndarray,
    feature_names: Sequence[str],
    train_indices: Sequence[int],
    sample_metadata: Sequence[Mapping[str, Any]],
    profile_metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    """Store the latest point-in-time user preference profile from TRAIN rows."""
    value_names = tuple(profile_metadata.get("user_profile_value_feature_names", ()))
    mask_names = tuple(profile_metadata.get("user_profile_mask_feature_names", ()))
    names = tuple(str(item) for item in feature_names)
    name_to_index = {name: index for index, name in enumerate(names)}
    if not value_names or len(value_names) != len(mask_names):
        raise ModelSchemaError("User-profile value and mask feature schemas are incomplete.")

    try:
        latest_index = max(
            (int(index) for index in train_indices),
            key=lambda index: int(sample_metadata[index].get("decision_time")),
        )
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        raise ModelSchemaError("A latest chronological TRAIN row is required for the user-profile snapshot.") from error

    sample = sample_metadata[latest_index]
    if not isinstance(sample, Mapping):
        raise ModelSchemaError("Latest TRAIN sample metadata is invalid for the user profile.")
    cutoff_policy = str(sample.get("user_profile_cutoff_policy", "")).strip().upper()
    feature_scope = str(sample.get("user_profile_feature_scope", "")).strip().upper()
    if cutoff_policy != USER_PROFILE_CUTOFF_POLICY:
        raise ModelSchemaError("User-profile sample does not declare the strict prior-trades cutoff policy.")
    if feature_scope != USER_PROFILE_FEATURE_SCOPE:
        raise ModelSchemaError("User-profile sample does not keep preferences separate from performance.")

    values: Dict[str, float] = {}
    validity: Dict[str, bool] = {}
    for value_name, mask_name in zip(value_names, mask_names):
        if value_name not in name_to_index or mask_name not in name_to_index:
            raise ModelSchemaError("User-profile snapshot feature names do not match the model input schema.")
        raw_value = float(features[latest_index, name_to_index[value_name]])
        raw_mask = float(features[latest_index, name_to_index[mask_name]])
        if not math.isfinite(raw_value) or not math.isfinite(raw_mask) or raw_mask not in (0.0, 1.0):
            raise ModelSchemaError("User-profile snapshot contains invalid numeric values or masks.")
        values[value_name.removeprefix("user_profile.")] = raw_value if raw_mask else 0.0
        validity[value_name.removeprefix("user_profile.")] = bool(raw_mask)

    try:
        decision_time = int(sample.get("decision_time"))
        input_trade_count = int(sample.get("user_profile_input_trade_count"))
    except (TypeError, ValueError, OverflowError) as error:
        raise ModelSchemaError("User-profile snapshot timing or source trade count is invalid.") from error
    if decision_time < 0 or input_trade_count < 0:
        raise ModelSchemaError("User-profile snapshot timing and source trade count must be non-negative.")

    return {
        "source": "LATEST_CHRONOLOGICAL_TRAIN_ROW",
        "decision_time": decision_time,
        "input_trade_count": input_trade_count,
        "cutoff_policy": cutoff_policy,
        "scope": feature_scope,
        "feature_names": [str(name) for name in value_names],
        "values": values,
        "validity": validity,
        "valid_feature_count": int(sum(validity.values())),
        "performance_in_features": False,
    }


def _identity_dict(identity: Any) -> Dict[str, str]:
    if identity is None:
        raise ModelValidationError("A complete TradingBot identity is required.")
    if callable(getattr(identity, "as_dict", None)):
        value = identity.as_dict()
    elif isinstance(identity, Mapping):
        value = dict(identity)
    else:
        value = {
            name: getattr(identity, name, None)
            for name in ("user_id", "market", "strategy_id", "tradingbot_id")
        }
    required = ("user_id", "market", "strategy_id", "tradingbot_id")
    result: Dict[str, str] = {}
    for name in required:
        raw = value.get(name)
        if raw is None or not str(raw).strip():
            raise ModelValidationError(f"Identity is missing required field '{name}'.")
        resolved = str(raw).strip()
        if name == "market":
            resolved = normalize_market(resolved)
        result[name] = resolved
    return result


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class TradingMicroModel(nn.Module):
    """Multi-head model predicting WAIT/BUY/SELL and ATR-relative trade levels."""

    architecture_version = MODEL_FORMAT_VERSION
    action_classes = ACTION_CLASSES
    price_target_fields = PRICE_TARGET_FIELDS
    price_target_units = PRICE_TARGET_UNITS
    price_parameterization = PRICE_PARAMETERIZATION

    def __init__(
        self,
        input_size: int,
        hidden_1: int = DEFAULT_HIDDEN_SIZES[0],
        hidden_2: int = DEFAULT_HIDDEN_SIZES[1],
        hidden_3: int = DEFAULT_HIDDEN_SIZES[2],
    ) -> None:
        super().__init__()
        dimensions = (input_size, hidden_1, hidden_2, hidden_3)
        if any(isinstance(value, bool) or int(value) <= 0 for value in dimensions):
            raise ModelValidationError("Model input and hidden dimensions must be positive integers.")

        self.input_size = int(input_size)
        self.hidden_sizes = (int(hidden_1), int(hidden_2), int(hidden_3))
        self.backbone = nn.Sequential(
            nn.Linear(self.input_size, self.hidden_sizes[0]),
            nn.LayerNorm(self.hidden_sizes[0]),
            nn.GELU(),
            nn.Dropout(DEFAULT_DROPOUT_1),
            nn.Linear(self.hidden_sizes[0], self.hidden_sizes[1]),
            nn.LayerNorm(self.hidden_sizes[1]),
            nn.GELU(),
            nn.Dropout(DEFAULT_DROPOUT_2),
            nn.Linear(self.hidden_sizes[1], self.hidden_sizes[2]),
            nn.LayerNorm(self.hidden_sizes[2]),
            nn.GELU(),
        )
        self.action_head = nn.Linear(self.hidden_sizes[2], len(ACTION_CLASSES))
        self.price_head = nn.Linear(self.hidden_sizes[2], len(PRICE_TARGET_FIELDS))
        self.outcome_head = nn.Linear(self.hidden_sizes[2], 1)
        self.model_target_schema = MODEL_TARGET_SCHEMA

    def forward(self, features: Tensor) -> Dict[str, Tensor]:
        """Return action probabilities, positive risk distances and outcome score."""
        if not isinstance(features, Tensor) or features.ndim != 2:
            raise ModelValidationError("Model input must be a two-dimensional tensor.")
        if features.shape[1] != self.input_size:
            raise ModelValidationError(
                f"Model expects {self.input_size} input features, received {features.shape[1]}."
            )
        if not torch.is_floating_point(features):
            features = features.float()
        if not torch.isfinite(features).all():
            raise ModelValidationError("Model input contains NaN or infinite values.")

        latent = self.backbone(features)
        action_logits = self.action_head(latent)
        action_probabilities = torch.softmax(action_logits, dim=1)
        raw_price_parameters = self.price_head(latent)
        entry_offset = raw_price_parameters[:, 0:1]
        stop_loss_distance = nn.functional.softplus(raw_price_parameters[:, 1:2]) + MIN_PRICE_DISTANCE_ATR
        take_profit_distance = nn.functional.softplus(raw_price_parameters[:, 2:3]) + MIN_PRICE_DISTANCE_ATR
        price_parameters = torch.cat(
            (entry_offset, stop_loss_distance, take_profit_distance),
            dim=1,
        )
        outcome_logit = self.outcome_head(latent)
        outcome_probability = torch.sigmoid(outcome_logit)
        confidence, predicted_action_index = torch.max(action_probabilities, dim=1)

        return {
            "action_logits": action_logits,
            "action_probabilities": action_probabilities,
            "predicted_action_index": predicted_action_index,
            "confidence": confidence.reshape(-1, 1),
            "price_parameters": price_parameters,
            "entry_offset": entry_offset,
            "stop_loss_distance": stop_loss_distance,
            "take_profit_distance": take_profit_distance,
            "tp_before_sl_logit": outcome_logit,
            "tp_before_sl_probability": outcome_probability,
            "outcome_logit": outcome_logit,
            "outcome_probability": outcome_probability,
        }


# ============================================================================
# TARGET CONVERSION AND LOSS
# ============================================================================

def _targets_to_price_parameters(
    action_targets: Tensor,
    price_targets: Tensor,
) -> Tensor:
    """Convert absolute-order ATR offsets into entry and positive risk distances."""
    if price_targets.ndim != 2 or price_targets.shape[1] != 3:
        raise ModelValidationError("price_targets must have shape (samples, 3).")
    if action_targets.ndim != 1 or action_targets.shape[0] != price_targets.shape[0]:
        raise ModelValidationError("Action and price target row counts do not match.")
    entry = price_targets[:, 0]
    stop = price_targets[:, 1]
    target = price_targets[:, 2]
    is_buy = action_targets == ACTION_TO_INDEX["BUY"]
    is_sell = action_targets == ACTION_TO_INDEX["SELL"]
    stop_distance = torch.where(is_buy, entry - stop, stop - entry)
    take_distance = torch.where(is_buy, target - entry, entry - target)
    directional = is_buy | is_sell
    stop_distance = torch.where(directional, stop_distance, torch.zeros_like(stop_distance))
    take_distance = torch.where(directional, take_distance, torch.zeros_like(take_distance))
    return torch.stack((entry, stop_distance, take_distance), dim=1)


def masked_smooth_l1(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    sample_weights: Optional[Tensor] = None,
) -> Tensor:
    """Calculate a masked smooth-L1 loss without including unavailable targets."""
    if prediction.shape != target.shape or target.shape != mask.shape:
        raise ValueError("Prediction, target and mask shapes must match.")
    safe_mask = torch.nan_to_num(mask.to(dtype=prediction.dtype), nan=0.0, posinf=0.0, neginf=0.0)
    safe_mask = safe_mask.clamp_min(0.0)
    if sample_weights is not None:
        weights = sample_weights.reshape(-1, 1).to(dtype=prediction.dtype, device=prediction.device)
        if weights.shape[0] != prediction.shape[0]:
            raise ValueError("sample_weights row count does not match price targets.")
        safe_mask = safe_mask * weights
    raw_loss = nn.functional.smooth_l1_loss(prediction, target, reduction="none")
    return (raw_loss * safe_mask).sum() / safe_mask.sum().clamp_min(1.0)


def compute_loss(
    outputs: Mapping[str, Tensor],
    targets: Any,
    *,
    action_loss_weight: float = DEFAULT_ACTION_LOSS_WEIGHT,
    price_loss_weight: float = DEFAULT_PRICE_LOSS_WEIGHT,
    outcome_loss_weight: float = DEFAULT_OUTCOME_LOSS_WEIGHT,
    return_metrics: bool = True,
) -> Tuple[Tensor, Dict[str, float]]:
    """Calculate weighted action, masked price and optional outcome losses."""
    if not isinstance(outputs, Mapping):
        raise ModelValidationError("Model outputs must be a mapping of named tensors.")

    action_logits = outputs.get("action_logits")
    if not isinstance(action_logits, Tensor) or action_logits.ndim != 2 or action_logits.shape[1] != 3:
        raise ModelValidationError("Model outputs do not contain three-class action logits.")
    if not isinstance(targets, Mapping):
        action_targets = torch.as_tensor(targets, dtype=torch.long, device=action_logits.device).reshape(-1)
        if action_targets.shape[0] != action_logits.shape[0]:
            raise ModelValidationError("Action target count does not match model output rows.")
        action_loss = nn.functional.cross_entropy(action_logits, action_targets)
        total = float(action_loss_weight) * action_loss
        if not return_metrics:
            return total, {}
        return total, {
            "loss": float(total.detach().cpu().item()),
            "action_loss": float(action_loss.detach().cpu().item()),
            "price_loss": 0.0,
            "outcome_loss": 0.0,
        }

    action_targets = torch.as_tensor(
        targets.get("action_targets"), dtype=torch.long, device=action_logits.device
    ).reshape(-1)
    if action_targets.shape[0] != action_logits.shape[0]:
        raise ModelValidationError("Action target count does not match model output rows.")
    if not torch.all((action_targets >= 0) & (action_targets < len(ACTION_CLASSES))):
        raise ModelValidationError("Action targets must use WAIT=0, BUY=1 or SELL=2.")

    sample_weights = torch.as_tensor(
        targets.get("sample_weights", torch.ones_like(action_targets, dtype=torch.float32)),
        dtype=action_logits.dtype,
        device=action_logits.device,
    ).reshape(-1)
    if sample_weights.shape[0] != action_targets.shape[0] or not torch.isfinite(sample_weights).all():
        raise ModelValidationError("Sample weights are invalid or do not align with action targets.")
    if torch.any(sample_weights <= 0.0):
        raise ModelValidationError("Sample weights must be positive.")

    action_rows = nn.functional.cross_entropy(action_logits, action_targets, reduction="none")
    action_loss = (action_rows * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)

    price_target = torch.as_tensor(
        targets.get("price_targets"), dtype=action_logits.dtype, device=action_logits.device
    )
    price_masks = torch.as_tensor(
        targets.get("price_target_masks"), dtype=torch.bool, device=action_logits.device
    )
    if price_target.shape != (action_targets.shape[0], 3):
        raise ModelValidationError("price_targets must have shape (samples, 3).")
    if price_masks.shape != price_target.shape:
        raise ModelValidationError("price_target_masks must have the same shape as price_targets.")
    if not torch.isfinite(price_target).all():
        raise ModelValidationError("Price targets contain NaN or infinite values.")

    parameter_targets = _targets_to_price_parameters(action_targets, price_target)
    entry_mask = price_masks[:, 0]
    stop_mask = price_masks[:, 0] & price_masks[:, 1]
    take_mask = price_masks[:, 0] & price_masks[:, 2]
    parameter_masks = torch.stack((entry_mask, stop_mask, take_mask), dim=1)
    price_prediction = outputs.get("price_parameters")
    if not isinstance(price_prediction, Tensor) or price_prediction.shape != parameter_targets.shape:
        raise ModelValidationError("Model price output does not match the three price target parameters.")
    price_loss = masked_smooth_l1(
        price_prediction,
        parameter_targets,
        parameter_masks,
        sample_weights,
    )

    outcome_loss = action_loss.new_zeros(())
    outcome_targets = targets.get("outcome_targets")
    outcome_mask = targets.get("outcome_mask")
    outcome_logits = outputs.get("outcome_logit")
    if outcome_targets is not None and outcome_mask is not None and isinstance(outcome_logits, Tensor):
        outcome_target_tensor = torch.as_tensor(
            outcome_targets, dtype=outcome_logits.dtype, device=outcome_logits.device
        ).reshape(-1, 1)
        outcome_mask_tensor = torch.as_tensor(
            outcome_mask, dtype=torch.bool, device=outcome_logits.device
        ).reshape(-1, 1)
        if outcome_target_tensor.shape != outcome_logits.shape or outcome_mask_tensor.shape != outcome_logits.shape:
            raise ModelValidationError("Outcome targets and masks must have shape (samples, 1).")
        if outcome_mask_tensor.any():
            known_targets = outcome_target_tensor[outcome_mask_tensor]
            if not torch.isfinite(known_targets).all() or not torch.all((known_targets == 0) | (known_targets == 1)):
                raise ModelValidationError("Known outcome targets must use 0=SL_FIRST and 1=TP_FIRST.")
            outcome_weights = sample_weights.reshape(-1, 1) * outcome_mask_tensor.to(sample_weights.dtype)
            safe_outcome_targets = torch.where(
                outcome_mask_tensor,
                outcome_target_tensor,
                torch.zeros_like(outcome_target_tensor),
            )
            raw_outcome = nn.functional.binary_cross_entropy_with_logits(
                outcome_logits,
                safe_outcome_targets,
                reduction="none",
            )
            outcome_loss = (raw_outcome * outcome_weights).sum() / outcome_weights.sum().clamp_min(1e-8)

    weights = (
        _finite_float(action_loss_weight, "action_loss_weight", minimum=0.0),
        _finite_float(price_loss_weight, "price_loss_weight", minimum=0.0),
        _finite_float(outcome_loss_weight, "outcome_loss_weight", minimum=0.0),
    )
    total_loss = weights[0] * action_loss + weights[1] * price_loss + weights[2] * outcome_loss
    if not torch.isfinite(total_loss):
        raise FloatingPointError("The combined multi-output training loss is not finite.")
    if not return_metrics:
        return total_loss, {}

    return total_loss, {
        "loss": float(total_loss.detach().cpu().item()),
        "action_loss": float(action_loss.detach().cpu().item()),
        "price_loss": float(price_loss.detach().cpu().item()),
        "outcome_loss": float(outcome_loss.detach().cpu().item()),
    }


# ============================================================================
# DATASET VALIDATION
# ============================================================================

def _normalize_training_dataset(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate the autonomous multi-output dataset and chronological splits."""
    if not isinstance(dataset, Mapping):
        raise ModelValidationError("Training dataset must be a mapping.")
    if dataset.get("target") != DATASET_TARGET_NAME:
        raise ModelSchemaError("Training dataset target does not match the autonomous target schema.")
    declared_schema = str(dataset.get("model_target_schema", "")).strip().upper()
    if declared_schema != MODEL_TARGET_SCHEMA:
        raise ModelSchemaError("Dataset model_target_schema is incompatible with autonomous training.")
    if dataset_engine is None:
        raise ModelDependencyError("engine.dataset is unavailable.")

    report = dataset_engine.validate_training_dataset(dataset)
    if not isinstance(report, Mapping) or report.get("valid") is not True:
        errors = report.get("errors", []) if isinstance(report, Mapping) else []
        raise ModelValidationError("Training dataset is invalid: " + "; ".join(str(item) for item in errors))

    features = _finite_matrix(dataset.get("features"), "features")
    sample_count = int(features.shape[0])
    actions = np.asarray(dataset.get("action_targets", dataset.get("targets", [])), dtype=np.int64).reshape(-1)
    prices = np.asarray(dataset.get("price_targets", []), dtype=np.float32)
    price_masks = np.asarray(dataset.get("price_target_masks", []), dtype=bool)
    sample_weights = np.asarray(dataset.get("sample_weights", []), dtype=np.float32).reshape(-1)
    outcomes = np.asarray(dataset.get("outcome_targets", np.full(sample_count, -1)), dtype=np.int64).reshape(-1)
    outcome_mask = np.asarray(dataset.get("outcome_mask", np.zeros(sample_count)), dtype=bool).reshape(-1)

    if actions.shape != (sample_count,) or not np.all(np.isin(actions, (0, 1, 2))):
        raise ModelValidationError("action_targets must contain one WAIT/BUY/SELL index per sample.")
    if prices.shape != (sample_count, 3) or price_masks.shape != (sample_count, 3):
        raise ModelValidationError("Price target and mask arrays must have shape (samples, 3).")
    if sample_weights.shape != (sample_count,) or not np.all(np.isfinite(sample_weights)) or np.any(sample_weights <= 0.0):
        raise ModelValidationError("sample_weights must contain finite positive weights for every sample.")
    if outcomes.shape != (sample_count,) or outcome_mask.shape != (sample_count,):
        raise ModelValidationError("Outcome targets and masks must align with action targets.")
    if not np.all(np.isfinite(prices)):
        raise ModelValidationError("price_targets contain NaN or infinite values.")
    if np.any(~np.isin(outcomes[outcome_mask], (0, 1))):
        raise ModelValidationError("Known outcome_targets must use 0=SL_FIRST and 1=TP_FIRST.")
    if np.any(outcome_mask & (outcomes < 0)):
        raise ModelValidationError("Known outcome masks cannot point to an unknown outcome target.")

    buy_rows = actions == ACTION_TO_INDEX["BUY"]
    sell_rows = actions == ACTION_TO_INDEX["SELL"]
    wait_rows = actions == ACTION_TO_INDEX["WAIT"]
    directional_rows = buy_rows | sell_rows
    if np.any(directional_rows & ~np.all(price_masks, axis=1)):
        raise ModelValidationError("Every BUY/SELL sample must provide ENTRY, SL and TP targets.")
    if np.any(wait_rows & np.any(price_masks, axis=1)):
        raise ModelValidationError("WAIT samples must not contain price target masks.")
    if np.any(wait_rows & (np.max(np.abs(prices), axis=1) > 1e-7)):
        raise ModelValidationError("WAIT samples must have zero price targets.")
    if np.any(buy_rows & ~((prices[:, 1] < prices[:, 0]) & (prices[:, 0] < prices[:, 2]))):
        raise ModelValidationError("BUY targets must satisfy SL < ENTRY < TP in ATR-offset space.")
    if np.any(sell_rows & ~((prices[:, 2] < prices[:, 0]) & (prices[:, 0] < prices[:, 1]))):
        raise ModelValidationError("SELL targets must satisfy TP < ENTRY < SL in ATR-offset space.")

    feature_names = tuple(str(item).strip() for item in dataset.get("feature_names", ()))
    if len(feature_names) != features.shape[1] or any(not item for item in feature_names):
        raise ModelSchemaError("feature_names do not match the feature matrix width.")
    if len(set(feature_names)) != len(feature_names):
        raise ModelSchemaError("feature_names must be unique.")
    feature_schema = dataset.get("feature_schema", {})
    if not isinstance(feature_schema, Mapping):
        raise ModelSchemaError("feature_schema must be a mapping.")
    if int(feature_schema.get("feature_count", -1)) != features.shape[1]:
        raise ModelSchemaError("feature_schema feature_count does not match the feature matrix.")
    schema_names = tuple(str(item) for item in feature_schema.get("feature_names", feature_names))
    if schema_names != feature_names:
        raise ModelSchemaError("feature_schema feature order does not match feature_names.")
    schema_hash = str(feature_schema.get("sha256") or dataset.get("feature_schema_hash") or "").strip().lower()
    expected_hash = _feature_schema_hash(feature_names)
    if schema_hash != expected_hash:
        raise ModelSchemaError("feature_schema hash does not match the ordered feature names.")

    price_action_metadata = _validate_price_action_contract(
        dataset,
        feature_schema,
        feature_names,
    )

    sample_metadata = dataset.get("sample_metadata", [])
    label_metadata = dataset.get("label_metadata", [])
    if not isinstance(sample_metadata, Sequence) or isinstance(sample_metadata, (str, bytes)) or len(sample_metadata) != sample_count:
        raise ModelValidationError("sample_metadata must align one-to-one with target rows.")
    if not isinstance(label_metadata, Sequence) or isinstance(label_metadata, (str, bytes)) or len(label_metadata) != sample_count:
        raise ModelValidationError("label_metadata must align one-to-one with target rows.")

    decision_times: list[int] = []
    available_times: list[int] = []
    for index, (sample, label) in enumerate(zip(sample_metadata, label_metadata)):
        if not isinstance(sample, Mapping) or not isinstance(label, Mapping):
            raise ModelValidationError(f"Sample and label metadata row {index} must be mappings.")
        try:
            decision_time = int(sample.get("decision_time"))
            cutoff_time = int(sample.get("feature_cutoff_time"))
            available_time = int(sample.get("label_available_at"))
        except (TypeError, ValueError, OverflowError) as error:
            raise ModelValidationError(f"Sample metadata row {index} has invalid time fields.") from error
        if cutoff_time != decision_time or available_time < decision_time:
            raise ModelSchemaError(f"Sample metadata row {index} violates point-in-time timing rules.")
        close_map = sample.get("latest_closed_candle_close_time_by_timeframe", {})
        if isinstance(close_map, Mapping):
            for timeframe, close_time in close_map.items():
                if close_time is not None and int(close_time) > decision_time:
                    raise ModelSchemaError(
                        f"Sample metadata row {index} contains a future {timeframe} feature candle."
                    )
        decision_times.append(decision_time)
        available_times.append(available_time)
        if int(label.get("action_index", -1)) != int(actions[index]):
            raise ModelValidationError(f"Label metadata row {index} does not match its action target.")

    splits = dataset.get("splits")
    if not isinstance(splits, Mapping):
        raise ModelValidationError("Dataset must contain chronological train/validation/test splits.")
    train_indices = _safe_index_list(splits.get("train_indices", []), "train_indices", sample_count)
    validation_indices = _safe_index_list(splits.get("validation_indices", []), "validation_indices", sample_count)
    test_indices = _safe_index_list(splits.get("test_indices", []), "test_indices", sample_count)
    all_indices = train_indices + validation_indices + test_indices
    if len(all_indices) != len(set(all_indices)):
        raise ModelValidationError("Chronological dataset splits overlap.")
    if not train_indices:
        raise ModelValidationError("Chronological train split is empty after purging.")

    for split_name, indices in (
        ("train", train_indices),
        ("validation", validation_indices),
        ("test", test_indices),
    ):
        split_times = [decision_times[index] for index in indices]
        if split_times != sorted(split_times):
            raise ModelValidationError(f"The {split_name} split is not chronological.")
    if validation_indices:
        validation_start = min(decision_times[index] for index in validation_indices)
        if max(decision_times[index] for index in train_indices) >= validation_start:
            raise ModelValidationError("Train and validation decisions are not chronologically separated.")
        if any(available_times[index] >= validation_start for index in train_indices):
            raise ModelValidationError("A training label crosses the validation boundary.")
    if validation_indices and test_indices:
        test_start = min(decision_times[index] for index in test_indices)
        if max(decision_times[index] for index in validation_indices) >= test_start:
            raise ModelValidationError("Validation and test decisions are not chronologically separated.")
        if any(available_times[index] >= test_start for index in validation_indices):
            raise ModelValidationError("A validation label crosses the test boundary.")

    action_counts = {name: int(np.sum(actions == index)) for name, index in ACTION_TO_INDEX.items()}
    train_action_counts = {name: int(np.sum(actions[train_indices] == index)) for name, index in ACTION_TO_INDEX.items()}
    warnings = [str(item) for item in dataset.get("warnings", [])]
    missing_classes = [name for name, count in train_action_counts.items() if count == 0]
    if missing_classes:
        warnings.append(
            "The training split has no examples for action class(es): " + ", ".join(missing_classes)
            + ". The corresponding action outputs cannot be learned reliably."
        )
    if not validation_indices:
        warnings.append("No chronological validation rows are available after purging.")
    if not test_indices:
        warnings.append("No independent chronological test rows are available after purging.")

    user_profile_snapshot = _build_user_profile_snapshot(
        features,
        feature_names,
        train_indices,
        sample_metadata,
        price_action_metadata,
    )

    return {
        "features": features,
        "action_targets": actions,
        "price_targets": prices,
        "price_target_masks": price_masks,
        "sample_weights": sample_weights,
        "outcome_targets": outcomes,
        "outcome_mask": outcome_mask,
        "feature_names": feature_names,
        "feature_schema_hash": schema_hash,
        "feature_schema": _json_safe_copy(dict(feature_schema), "Feature schema"),
        "price_action_metadata": price_action_metadata,
        "user_profile_snapshot": user_profile_snapshot,
        "train_indices": np.asarray(train_indices, dtype=np.int64),
        "validation_indices": np.asarray(validation_indices, dtype=np.int64),
        "test_indices": np.asarray(test_indices, dtype=np.int64),
        "sample_metadata": list(sample_metadata),
        "label_metadata": list(label_metadata),
        "dataset_id": str(dataset.get("dataset_id", "")),
        "identity": dataset.get("identity"),
        "market": str(dataset.get("market", "")).upper(),
        "action_counts": action_counts,
        "train_action_counts": train_action_counts,
        "warnings": warnings,
        "stats": dict(dataset.get("stats", {})) if isinstance(dataset.get("stats"), Mapping) else {},
    }


def _validate_training_scaler(scaler: Any, normalized: Mapping[str, Any]) -> None:
    """Verify the fitted scaler belongs to this dataset and its exact feature order."""
    feature_names = tuple(normalized.get("feature_names", ()))
    if not feature_names:
        raise ModelSchemaError("Training dataset has no explicit feature order.")
    scaler_names = tuple(getattr(scaler, "feature_names", ()) or ())
    if scaler_names != feature_names:
        raise ModelSchemaError("Fitted scaler feature order does not match the training dataset.")
    mean = np.asarray(getattr(scaler, "mean", []), dtype=np.float64).reshape(-1)
    std = np.asarray(getattr(scaler, "std", []), dtype=np.float64).reshape(-1)
    if mean.size != len(feature_names) or std.size != len(feature_names):
        raise ModelSchemaError("Fitted scaler dimensions do not match the training feature count.")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0.0):
        raise ModelSchemaError("Fitted scaler statistics are invalid.")
    if str(getattr(scaler, "fit_scope", "")).upper() != "TRAIN_SPLIT_ONLY":
        raise ModelSchemaError("Scaler must be fitted exclusively on training rows.")
    if int(getattr(scaler, "fit_sample_count", -1)) != len(normalized["train_indices"]):
        raise ModelSchemaError("Scaler was not fitted on exactly the dataset training split.")
    if str(getattr(scaler, "feature_schema_hash", "")) != str(normalized.get("feature_schema_hash", "")):
        raise ModelSchemaError("Scaler feature schema hash does not match the dataset.")
    expected_id = str(normalized.get("dataset_id") or "")
    actual_id = str(getattr(scaler, "fit_dataset_id", None) or "")
    if expected_id and actual_id and expected_id != actual_id:
        raise ModelSchemaError("Scaler was fitted against a different training dataset.")


# ============================================================================
# METRICS AND TRAINING
# ============================================================================

def _emit_training_progress(
    callback: Optional[Callable[[int, str, str], None]],
    progress: int,
    stage: str,
    message: str,
) -> None:
    """Report training progress without interrupting model training."""
    if callback is None:
        return
    try:
        callback(max(0, min(100, int(progress))), str(stage), str(message))
    except Exception as error:
        print(f"[TRAIN][WARNING] Progress callback failed: {error}", flush=True)


class _TrainingProgressReporter:
    """Forward monotonic 0-100 progress and suppress redundant updates."""

    def __init__(
        self,
        callback: Optional[Callable[[int, str, str], None]],
    ) -> None:
        self.callback = callback
        self.last_progress = -1
        self.last_stage = ""

    def __call__(self, progress: int, stage: str, message: str) -> None:
        try:
            value = max(0, min(100, int(progress)))
        except (TypeError, ValueError, OverflowError):
            value = self.last_progress if self.last_progress >= 0 else 0
        value = max(value, self.last_progress)
        normalized_stage = str(stage)
        normalized_message = str(message)
        if value == self.last_progress and normalized_stage == self.last_stage:
            return
        self.last_progress = value
        self.last_stage = normalized_stage
        _emit_training_progress(
            self.callback,
            value,
            normalized_stage,
            normalized_message,
        )


def _batch_targets_to_mapping(batch: Sequence[Tensor]) -> Dict[str, Tensor]:
    features, actions, prices, masks, weights, outcomes, outcome_mask = batch
    return {
        "action_targets": actions,
        "price_targets": prices,
        "price_target_masks": masks,
        "sample_weights": weights,
        "outcome_targets": outcomes,
        "outcome_mask": outcome_mask,
    }


def _evaluate_split(
    model: TradingMicroModel,
    features: np.ndarray,
    actions: np.ndarray,
    prices: np.ndarray,
    price_masks: np.ndarray,
    weights: np.ndarray,
    outcomes: np.ndarray,
    outcome_mask: np.ndarray,
    *,
    batch_size: int = 1024,
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
    progress_start: Optional[int] = None,
    progress_end: Optional[int] = None,
    progress_stage: str = "Phase E | EVALUATION",
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evaluate one chronological split without updating model parameters."""
    if len(actions) == 0:
        if progress_callback is not None and progress_end is not None:
            _emit_training_progress(
                progress_callback,
                int(progress_end),
                progress_stage,
                "No samples are available for this evaluation split.",
            )
        return {
            "sample_count": 0,
            "loss": None,
            "action_accuracy": None,
            "macro_recall": None,
            "mean_confidence": None,
            "price_mae_atr": None,
            "outcome_accuracy": None,
        }
    model.eval()
    selected_device = device or next(model.parameters()).device
    use_pinned_memory = selected_device.type == "cuda"
    tensor_set = TensorDataset(
        torch.from_numpy(np.asarray(features, dtype=np.float32)),
        torch.from_numpy(np.asarray(actions, dtype=np.int64)),
        torch.from_numpy(np.asarray(prices, dtype=np.float32)),
        torch.from_numpy(np.asarray(price_masks, dtype=np.bool_)),
        torch.from_numpy(np.asarray(weights, dtype=np.float32)),
        torch.from_numpy(np.asarray(outcomes, dtype=np.float32)),
        torch.from_numpy(np.asarray(outcome_mask, dtype=np.bool_)),
    )
    loader = DataLoader(
        tensor_set,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        pin_memory=use_pinned_memory,
    )
    loss_total = 0.0
    rows_total = 0
    action_true: list[np.ndarray] = []
    action_pred: list[np.ndarray] = []
    confidences: list[np.ndarray] = []
    price_errors: list[np.ndarray] = []
    outcome_true: list[np.ndarray] = []
    outcome_pred: list[np.ndarray] = []
    progress_width = (
        int(progress_end) - int(progress_start)
        if progress_start is not None and progress_end is not None
        else 0
    )
    if progress_callback is not None and progress_start is not None:
        _emit_training_progress(
            progress_callback,
            int(progress_start),
            progress_stage,
            "Evaluation started.",
        )
    loader_count = max(1, len(loader))
    last_reported_progress: Optional[int] = None
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            device_batch = tuple(
                tensor.to(selected_device, non_blocking=use_pinned_memory)
                for tensor in batch
            )
            batch_x = device_batch[0]
            batch_targets = _batch_targets_to_mapping(device_batch)
            output = model(batch_x)
            loss, _ = compute_loss(output, batch_targets, return_metrics=False)
            count = int(batch_x.shape[0])
            loss_total += float(loss.cpu().item()) * count
            rows_total += count
            probabilities = output["action_probabilities"]
            predicted = torch.argmax(probabilities, dim=1)
            action_true.append(device_batch[1].detach().cpu().numpy())
            action_pred.append(predicted.detach().cpu().numpy())
            confidences.append(torch.max(probabilities, dim=1).values.detach().cpu().numpy())
            parameter_targets = _targets_to_price_parameters(device_batch[1], device_batch[2])
            parameter_masks = torch.stack(
                (device_batch[3][:, 0], device_batch[3][:, 0] & device_batch[3][:, 1], device_batch[3][:, 0] & device_batch[3][:, 2]),
                dim=1,
            )
            parameter_prediction = output["price_parameters"]
            selected = parameter_masks
            if selected.any():
                price_errors.append(
                    torch.abs(parameter_prediction - parameter_targets)[selected].detach().cpu().numpy()
                )
            known = device_batch[6]
            if known.any():
                outcome_true.append(device_batch[5][known].detach().cpu().numpy().astype(np.int64))
                outcome_pred.append((output["outcome_probability"][known] >= 0.5).long().detach().cpu().numpy().reshape(-1))

            if progress_callback is not None and progress_start is not None and progress_end is not None:
                fraction = float(batch_index) / float(loader_count)
                current_progress = int(round(int(progress_start) + progress_width * fraction))
                if current_progress != last_reported_progress or batch_index == loader_count:
                    _emit_training_progress(
                        progress_callback,
                        current_progress,
                        progress_stage,
                        f"Evaluated {min(batch_index * max(1, int(batch_size)), len(actions))}/{len(actions)} samples.",
                    )
                    last_reported_progress = current_progress

    truth = np.concatenate(action_true) if action_true else np.empty((0,), dtype=np.int64)
    prediction = np.concatenate(action_pred) if action_pred else np.empty((0,), dtype=np.int64)
    class_recalls = []
    for class_index in range(3):
        selected = truth == class_index
        if np.any(selected):
            class_recalls.append(float(np.mean(prediction[selected] == class_index)))
    errors = np.concatenate(price_errors) if price_errors else np.empty((0,), dtype=np.float64)
    known_outcomes = np.concatenate(outcome_true) if outcome_true else np.empty((0,), dtype=np.int64)
    predicted_outcomes = np.concatenate(outcome_pred) if outcome_pred else np.empty((0,), dtype=np.int64)
    return {
        "sample_count": int(rows_total),
        "loss": float(loss_total / max(1, rows_total)),
        "action_accuracy": float(np.mean(truth == prediction)) if truth.size else None,
        "macro_recall": float(np.mean(class_recalls)) if class_recalls else None,
        "action_counts": {name: int(np.sum(truth == index)) for name, index in ACTION_TO_INDEX.items()},
        "mean_confidence": float(np.mean(np.concatenate(confidences))) if confidences else None,
        "price_mae_atr": float(np.mean(errors)) if errors.size else None,
        "price_parameter_mae_atr": errors.tolist() if errors.size else [],
        "outcome_accuracy": float(np.mean(known_outcomes == predicted_outcomes)) if known_outcomes.size else None,
        "outcome_sample_count": int(known_outcomes.size),
    }


def train_model(
    dataset: Mapping[str, Any],
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    *,
    patience: int = DEFAULT_EARLY_STOPPING_PATIENCE,
    min_delta: float = DEFAULT_MIN_DELTA,
    hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
    scaling_method: str = DEFAULT_SCALING_METHOD,
    action_loss_weight: float = DEFAULT_ACTION_LOSS_WEIGHT,
    price_loss_weight: float = DEFAULT_PRICE_LOSS_WEIGHT,
    outcome_loss_weight: float = DEFAULT_OUTCOME_LOSS_WEIGHT,
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
) -> Tuple[TradingMicroModel, Any, Dict[str, Any]]:
    """Train the autonomous action and trade-level model using train-only scaling."""
    progress = (
        progress_callback
        if isinstance(progress_callback, _TrainingProgressReporter)
        else _TrainingProgressReporter(progress_callback)
    )
    phase_c_started = time.perf_counter()
    print("[PHASE C] Model preparation started.", flush=True)
    _emit_training_progress(
        progress,
        40,
        "Phase C | C1/4 DATASET VALIDATION",
        "Validating the combined Market, Price Action and User Profile dataset.",
    )
    normalized = _normalize_training_dataset(dataset)
    _emit_training_progress(
        progress,
        42,
        "Phase C | C1/4 DATASET VALIDATION",
        f"Dataset validated | samples={len(normalized['action_targets'])} | features={len(normalized['feature_names'])}.",
    )
    if isinstance(epochs, bool) or int(epochs) <= 0:
        raise ModelValidationError("epochs must be a positive integer.")
    if isinstance(batch_size, bool) or int(batch_size) <= 0:
        raise ModelValidationError("batch_size must be a positive integer.")
    if isinstance(patience, bool) or int(patience) < 0:
        raise ModelValidationError("patience must be a non-negative integer.")
    learning_rate = _finite_float(learning_rate, "learning_rate", minimum=1e-12)
    weight_decay = _finite_float(weight_decay, "weight_decay", minimum=0.0)
    min_delta = _finite_float(min_delta, "min_delta", minimum=0.0)
    hidden = tuple(int(value) for value in hidden_sizes)
    if len(hidden) != 3 or any(value <= 0 for value in hidden):
        raise ModelValidationError("hidden_sizes must contain three positive integers.")
    loss_weights = (
        _finite_float(action_loss_weight, "action_loss_weight", minimum=0.0),
        _finite_float(price_loss_weight, "price_loss_weight", minimum=0.0),
        _finite_float(outcome_loss_weight, "outcome_loss_weight", minimum=0.0),
    )
    if loss_weights[0] <= 0.0:
        raise ModelValidationError("action_loss_weight must be greater than zero.")
    if scaling_engine is None:
        raise ModelDependencyError("engine.scaling is unavailable.")

    device = _resolve_training_device()
    device_metadata = _training_device_metadata(device)
    use_pinned_memory = device.type == "cuda"
    if use_pinned_memory:
        torch.cuda.reset_peak_memory_stats(device)
        total_vram_gb = float(device_metadata["gpu_total_memory_bytes"]) / (1024.0 ** 3)
        print(
            f"[DEVICE] CUDA selected | device={device} | gpu={device_metadata['gpu_name']} | "
            f"vram_total={total_vram_gb:.2f}GB",
            flush=True,
        )
    else:
        if DEFAULT_TRAIN_DEVICE == "auto" and not torch.cuda.is_available():
            print("[DEVICE] CUDA unavailable in this PyTorch environment | using CPU.", flush=True)
        else:
            print(
                f"[DEVICE] CPU selected for neural training | cuda_available={torch.cuda.is_available()}",
                flush=True,
            )

    set_seed(SEED)
    _emit_training_progress(
        progress,
        43,
        "Phase C | C2/4 SCALER FIT",
        "Fitting the feature scaler on TRAIN rows only.",
    )
    scaler = scaling_engine.fit_dataset_scaler(dataset, method=str(scaling_method))
    _emit_training_progress(
        progress,
        47,
        "Phase C | C2/4 SCALER FIT",
        "Train-only scaler statistics have been calculated.",
    )
    scaler_report = scaling_engine.validate_scaler(scaler)
    if not scaler_report.get("valid") or scaler.fit_scope != "TRAIN_SPLIT_ONLY":
        raise ModelSchemaError("Scaler is invalid or was not fitted exclusively on training rows.")
    _validate_training_scaler(scaler, normalized)
    _emit_training_progress(
        progress,
        49,
        "Phase C | C3/4 SCALER VALIDATION",
        "Scaler schema, feature order and TRAIN-only provenance are valid.",
    )
    scaled = scaling_engine.apply_scaler(
        normalized["features"],
        scaler,
        feature_names=normalized["feature_names"],
        feature_schema=normalized["feature_schema"],
    )
    _emit_training_progress(
        progress,
        52,
        "Phase C | C3/4 DATA TRANSFORMATION",
        "TRAIN, VALIDATION and TEST features were transformed with the fitted scaler.",
    )

    train_indices = normalized["train_indices"]
    validation_indices = normalized["validation_indices"]
    test_indices = normalized["test_indices"]
    train_tensors = TensorDataset(
        torch.from_numpy(scaled[train_indices]),
        torch.from_numpy(normalized["action_targets"][train_indices].astype(np.int64)),
        torch.from_numpy(normalized["price_targets"][train_indices].astype(np.float32)),
        torch.from_numpy(normalized["price_target_masks"][train_indices].astype(np.bool_)),
        torch.from_numpy(normalized["sample_weights"][train_indices].astype(np.float32)),
        torch.from_numpy(normalized["outcome_targets"][train_indices].astype(np.float32)),
        torch.from_numpy(normalized["outcome_mask"][train_indices].astype(np.bool_)),
    )
    effective_batch_size = min(int(batch_size), len(train_tensors))
    generator = torch.Generator()
    generator.manual_seed(SEED)
    loader = DataLoader(
        train_tensors,
        batch_size=max(1, effective_batch_size),
        shuffle=True,
        drop_last=False,
        generator=generator,
        pin_memory=use_pinned_memory,
    )
    _emit_training_progress(
        progress,
        56,
        "Phase C | C4/4 MODEL INITIALIZATION",
        f"Training tensors and DataLoader are ready | train_samples={len(train_tensors)} | batches={len(loader)}.",
    )

    model = TradingMicroModel(
        input_size=scaled.shape[1],
        hidden_1=hidden[0],
        hidden_2=hidden[1],
        hidden_3=hidden[2],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))
    best_state = _state_dict_to_cpu(model)
    best_monitor = math.inf
    best_epoch = 0
    stale_epochs = 0
    history: list[Dict[str, Any]] = []
    has_validation = len(validation_indices) > 0

    _emit_training_progress(
        progress,
        60,
        "Phase C | C4/4 MODEL INITIALIZATION",
        "Neural network, optimizer, scheduler and training loader are ready.",
    )
    print(
        "[PHASE C] Completed | "
        f"samples={len(normalized['action_targets'])} | "
        f"train_samples={len(train_indices)} | "
        f"features={scaled.shape[1]} | "
        f"batches={len(loader)} | "
        f"elapsed={time.perf_counter() - phase_c_started:.2f}s",
        flush=True,
    )

    phase_d_started = time.perf_counter()
    print(
        f"[PHASE D] Neural training started | epochs={int(epochs)} | "
        f"batch_size={effective_batch_size} | train_samples={len(train_tensors)}",
        flush=True,
    )
    _emit_training_progress(
        progress,
        60,
        "Phase D | D1/5 TRAIN EPOCHS",
        "Starting neural network training.",
    )
    batches_per_epoch = max(1, len(loader))
    for epoch in range(1, int(epochs) + 1):
        model.train()
        running_loss = 0.0
        seen_rows = 0
        for batch_index, batch in enumerate(loader, start=1):
            device_batch = tuple(
                tensor.to(device, non_blocking=use_pinned_memory)
                for tensor in batch
            )
            optimizer.zero_grad(set_to_none=True)
            outputs = model(device_batch[0])
            targets = _batch_targets_to_mapping(device_batch)
            loss, _ = compute_loss(
                outputs,
                targets,
                action_loss_weight=loss_weights[0],
                price_loss_weight=loss_weights[1],
                outcome_loss_weight=loss_weights[2],
                return_metrics=False,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite multi-output loss detected at epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRADIENT_NORM)
            optimizer.step()
            row_count = int(device_batch[0].shape[0])
            batch_loss = float(loss.detach().cpu().item())
            running_loss += batch_loss * row_count
            seen_rows += row_count
            epoch_fraction = (float(epoch - 1) + float(batch_index) / float(batches_per_epoch)) / float(epochs)
            batch_progress = 60 + min(19, int(math.floor(epoch_fraction * 20.0)))
            _emit_training_progress(
                progress,
                batch_progress,
                "Phase D | D2/5 BATCH PROCESSING",
                f"Epoch {epoch}/{int(epochs)} | batch {batch_index}/{batches_per_epoch} | loss={batch_loss:.6f}.",
            )

        scheduler.step()
        train_loss = running_loss / max(1, seen_rows)
        if has_validation:
            validation_metrics = _evaluate_split(
                model,
                scaled[validation_indices],
                normalized["action_targets"][validation_indices],
                normalized["price_targets"][validation_indices],
                normalized["price_target_masks"][validation_indices],
                normalized["sample_weights"][validation_indices],
                normalized["outcome_targets"][validation_indices],
                normalized["outcome_mask"][validation_indices],
                device=device,
            )
            monitor_loss = float(validation_metrics["loss"])
        else:
            validation_metrics = None
            monitor_loss = train_loss

        improved = monitor_loss < (best_monitor - min_delta)
        if improved:
            best_monitor = monitor_loss
            best_epoch = epoch
            best_state = _state_dict_to_cpu(model)
            stale_epochs = 0
        else:
            stale_epochs += 1

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "validation_loss": float(monitor_loss) if has_validation else None,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == int(epochs):
            validation_text = f" validation_loss={monitor_loss:.6f}" if has_validation else " validation_loss=unavailable"
            print(f"[TRAIN] epoch={epoch:04d} train_loss={train_loss:.6f}{validation_text}", flush=True)
        epoch_progress = 60 + min(19, int(math.floor((float(epoch) / float(epochs)) * 20.0)))
        _emit_training_progress(
            progress,
            epoch_progress,
            "Phase D | D1-D4 EPOCH / VALIDATION / EARLY STOPPING",
            f"Epoch {epoch}/{int(epochs)} | train_loss={train_loss:.6f} | monitor_loss={monitor_loss:.6f} | best_epoch={best_epoch}.",
        )
        if has_validation and int(patience) > 0 and stale_epochs >= int(patience):
            print(
                f"[PHASE D] Early stopping triggered | epoch={epoch} | best_epoch={best_epoch}",
                flush=True,
            )
            break

    model.load_state_dict(best_state, strict=True)
    model.eval()
    _emit_training_progress(
        progress,
        80,
        "Phase D | D5/5 BEST MODEL SELECTION",
        f"Best model weights restored from epoch {best_epoch}.",
    )
    print(
        "[PHASE D] Completed | "
        f"epochs_completed={len(history)} | best_epoch={best_epoch} | "
        f"early_stopped={len(history) < int(epochs)} | "
        f"elapsed={time.perf_counter() - phase_d_started:.2f}s",
        flush=True,
    )

    phase_e_started = time.perf_counter()
    print("[PHASE E] Final evaluation started.", flush=True)
    train_metrics = _evaluate_split(
        model,
        scaled[train_indices],
        normalized["action_targets"][train_indices],
        normalized["price_targets"][train_indices],
        normalized["price_target_masks"][train_indices],
        normalized["sample_weights"][train_indices],
        normalized["outcome_targets"][train_indices],
        normalized["outcome_mask"][train_indices],
        progress_callback=progress,
        progress_start=80,
        progress_end=83,
        progress_stage="Phase E | E1/7 FINAL TRAIN EVALUATION",
        device=device,
    )
    validation_metrics = _evaluate_split(
        model,
        scaled[validation_indices],
        normalized["action_targets"][validation_indices],
        normalized["price_targets"][validation_indices],
        normalized["price_target_masks"][validation_indices],
        normalized["sample_weights"][validation_indices],
        normalized["outcome_targets"][validation_indices],
        normalized["outcome_mask"][validation_indices],
        progress_callback=progress,
        progress_start=83,
        progress_end=86,
        progress_stage="Phase E | E2/7 FINAL VALIDATION EVALUATION",
        device=device,
    )
    test_metrics = _evaluate_split(
        model,
        scaled[test_indices],
        normalized["action_targets"][test_indices],
        normalized["price_targets"][test_indices],
        normalized["price_target_masks"][test_indices],
        normalized["sample_weights"][test_indices],
        normalized["outcome_targets"][test_indices],
        normalized["outcome_mask"][test_indices],
        progress_callback=progress,
        progress_start=86,
        progress_end=89,
        progress_stage="Phase E | E3/7 FINAL TEST EVALUATION",
        device=device,
    )
    _emit_training_progress(
        progress,
        89,
        "Phase E | E3/7 FINAL TEST EVALUATION",
        "Final TRAIN, VALIDATION and TEST evaluations are complete.",
    )
    print(
        "[PHASE E] Evaluation completed | "
        f"train_loss={train_metrics.get('loss')} | "
        f"validation_loss={validation_metrics.get('loss')} | "
        f"test_loss={test_metrics.get('loss')} | "
        f"elapsed={time.perf_counter() - phase_e_started:.2f}s",
        flush=True,
    )

    train_counts = normalized["train_action_counts"]
    missing_classes = [name for name in ACTION_CLASSES if train_counts.get(name, 0) == 0]
    warnings = list(dict.fromkeys(normalized["warnings"]))
    if missing_classes:
        warnings.append(
            "Training completed without examples for: " + ", ".join(missing_classes)
            + ". This checkpoint must not be used for autonomous execution until the missing classes are represented and the model is evaluated."
        )
    if not has_validation:
        warnings.append(
            "No chronological validation rows survived purging; early stopping used training loss. The model must remain DRAFT."
        )

    summary: Dict[str, Any] = {
        **normalized["stats"],
        "model_format_version": MODEL_FORMAT_VERSION,
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "dataset_target": DATASET_TARGET_NAME,
        "action_classes": list(ACTION_CLASSES),
        "action_to_index": dict(ACTION_TO_INDEX),
        "price_target_fields": list(PRICE_TARGET_FIELDS),
        "price_target_units": PRICE_TARGET_UNITS,
        "price_parameterization": PRICE_PARAMETERIZATION,
        "outcome_target": OUTCOME_TARGET_NAME,
        "dataset_id": normalized["dataset_id"],
        "market": normalized["market"],
        "input_features": int(scaled.shape[1]),
        "input_size": int(scaled.shape[1]),
        "feature_names": list(normalized["feature_names"]),
        "feature_order": list(normalized["feature_names"]),
        "feature_schema_hash": normalized["feature_schema_hash"],
        "feature_schema": dict(normalized["feature_schema"]),
        "price_action_contract": dict(normalized["price_action_metadata"]["price_action_contract"]),
        "price_action_dictionary": dict(normalized["price_action_metadata"]["price_action_dictionary"]),
        "price_action_dictionary_version": normalized["price_action_metadata"]["price_action_dictionary_version"],
        "price_action_schema_version": int(normalized["price_action_metadata"]["price_action_schema_version"]),
        "price_action_contract_sha256": normalized["price_action_metadata"]["price_action_contract_sha256"],
        "price_action_parameters": dict(normalized["price_action_metadata"]["price_action_parameters"]),
        "price_action_feature_names": list(normalized["price_action_metadata"]["price_action_feature_names"]),
        "price_action_input_feature_names": list(normalized["price_action_metadata"]["price_action_input_feature_names"]),
        "price_action_input_feature_count": int(normalized["price_action_metadata"]["price_action_input_feature_count"]),
        "timeframe_order": list(normalized["price_action_metadata"]["timeframe_order"]),
        "user_profile_schema": {
            "feature_names": list(normalized["price_action_metadata"]["user_profile_feature_names"]),
            "value_feature_names": list(normalized["price_action_metadata"]["user_profile_value_feature_names"]),
            "mask_feature_names": list(normalized["price_action_metadata"]["user_profile_mask_feature_names"]),
            "feature_count": int(normalized["price_action_metadata"]["user_profile_feature_count"]),
            "scope": normalized["price_action_metadata"]["user_profile_scope"],
            "cutoff_policy": USER_PROFILE_CUTOFF_POLICY,
            "performance_in_features": False,
        },
        "user_profile_snapshot": dict(normalized["user_profile_snapshot"]),
        "model_architecture": {
            "model_class_module": type(model).__module__,
            "model_class_name": type(model).__name__,
            "architecture_version": MODEL_FORMAT_VERSION,
            "input_size": int(scaled.shape[1]),
            "hidden_sizes": list(hidden),
            "heads": {
                "action": list(ACTION_CLASSES),
                "price": list(PRICE_TARGET_FIELDS),
                "outcome": OUTCOME_TARGET_NAME,
            },
        },
        "inference_contract_version": 2,
        "hidden_sizes": list(hidden),
        "epochs_requested": int(epochs),
        "epochs_completed": len(history),
        "best_epoch": int(best_epoch),
        "batch_size": int(effective_batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "early_stopping_patience": int(patience),
        "selection_metric": "VALIDATION_COMBINED_LOSS" if has_validation else "TRAIN_COMBINED_LOSS_FALLBACK",
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "validation_available": bool(has_validation),
        "test_sample_count": int(len(test_indices)),
        "scaling_method": str(scaling_method).strip().lower(),
        "scaler_fit_scope": str(scaler.fit_scope),
        "scaler_fit_sample_count": int(scaler.fit_sample_count),
        "loss_weights": {
            "action": loss_weights[0],
            "price": loss_weights[1],
            "outcome": loss_weights[2],
        },
        "missing_action_classes_in_train": missing_classes,
        "confidence_source": "MAX_SOFTMAX_ACTION_PROBABILITY",
        "calibration_status": "NOT_CALIBRATED",
        "training_warnings": warnings,
        "epoch_history": history,
        "trained_at": _utc_now(),
        "training_device": str(device),
        "training_device_type": str(device.type),
        "cuda_available_during_training": bool(device_metadata["cuda_available"]),
        "training_gpu_name": device_metadata["gpu_name"],
        "training_gpu_total_memory_bytes": device_metadata["gpu_total_memory_bytes"],
        "training_gpu_peak_memory_bytes": None,
        "production_ready": False,
    }

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        summary["training_gpu_peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
        model.to(torch.device("cpu"))
        torch.cuda.empty_cache()
    model.eval()
    print(
        f"[DEVICE] Training completed on {device} | "
        f"gpu_peak_memory={summary['training_gpu_peak_memory_bytes']}",
        flush=True,
    )
    return model, scaler, summary


# ============================================================================
# IDENTITY AND VERSION HELPERS
# ============================================================================

def _resolve_model_identity(
    market: str,
    identity: Optional[Any] = None,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> Any:
    """Resolve the exact TradingBot identity through the memory contract."""
    if memory_engine is None:
        raise ModelDependencyError("engine.memory is unavailable.")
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
    if identity is not None:
        values = _identity_dict(identity)
        if values["market"] != normalized_market:
            raise ModelValidationError("Identity market does not match the requested market.")
        return identity
    return resolve_identity(
        market=normalized_market,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )


def _record_version_id(record: Any) -> str:
    if isinstance(record, Mapping):
        value = record.get("version_id") or record.get("dataset_id")
    else:
        value = getattr(record, "version_id", None)
    if value is None or not str(value).strip():
        raise ModelSchemaError("Artifact storage did not return a version identifier.")
    return str(value)


def _generated_version_id(prefix: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{timestamp}_{uuid.uuid4().hex[:10]}"


def _dataset_timeframes(bundle: Mapping[str, Any]) -> list[str]:
    historical = bundle.get("historical_data", {})
    raw = historical.get("timeframes", []) if isinstance(historical, Mapping) else []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    selected = {str(value).strip().upper() for value in raw}
    return [value for value in SUPPORTED_TIMEFRAMES if value in selected]


def _load_data_bundle(
    market: str,
    identity: Any,
    *,
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
) -> Tuple[Dict[str, Any], Path]:
    """Load a reusable, validated Training Data Bundle or prepare a fresh one."""

    if memory_engine is None:
        raise ModelDependencyError("engine.memory is unavailable.")

    # First try to load an existing bundle whose source data is still current.
    reuse_bundle = getattr(
        memory_engine,
        "load_reusable_training_data_bundle",
        None,
    )

    result = None

    if callable(reuse_bundle):
        result = reuse_bundle(
            market,
            identity=identity,
            progress_callback=progress_callback,
        )

        if result is not None:
            print(
                "[TRAIN] Reusing existing Training Data Bundle.",
                flush=True,
            )

    # No reusable bundle exists, so prepare and store fresh training data.
    if result is None:
        prepare_and_store = getattr(
            memory_engine,
            "prepare_and_store_training_data",
            None,
        )

        if not callable(prepare_and_store):
            raise ModelDependencyError(
                "engine.memory.prepare_and_store_training_data is unavailable."
            )

        print(
            "[TRAIN] No reusable Training Data Bundle found. "
            "Preparing fresh training data.",
            flush=True,
        )

        result = prepare_and_store(
            market,
            identity=identity,
            progress_callback=progress_callback,
        )

    # Validate the returned bundle.
    if not isinstance(result, tuple) or len(result) != 2:
        raise ModelValidationError(
            "Training bundle storage returned an invalid result."
        )

    bundle, stored_path = result

    if not isinstance(bundle, Mapping):
        raise ModelValidationError(
            "engine.memory returned an invalid training bundle."
        )

    resolved_path = Path(stored_path).expanduser().resolve()

    if not resolved_path.is_file():
        raise ModelValidationError(
            "Training bundle was not persisted to RUNTIME."
        )

    return dict(bundle), resolved_path

def _build_autonomous_dataset(
    bundle: Mapping[str, Any],
    identity: Any,
    *,
    allow_heuristic_wait_training: bool = False,
    wait_sample_weight: float = 0.25,
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
) -> Dict[str, Any]:
    """Build the combined market, Price Action and user-profile dataset."""
    if dataset_engine is None:
        raise ModelDependencyError("engine.dataset is unavailable.")
    builder = getattr(dataset_engine, "build_training_dataset", None)
    if not callable(builder):
        raise ModelDependencyError("engine.dataset.build_training_dataset is unavailable.")
    result = builder(
        data_bundle=bundle,
        identity=_identity_dict(identity),
        require_identity=True,
        allow_heuristic_wait_training=bool(allow_heuristic_wait_training),
        wait_sample_weight=float(wait_sample_weight),
        progress_callback=progress_callback,
    )
    if not isinstance(result, Mapping):
        raise ModelValidationError("engine.dataset returned an invalid autonomous dataset.")
    return dict(result)


def _register_dataset_and_approve(dataset: Mapping[str, Any], identity: Any) -> str:
    if memory_engine is None:
        raise ModelDependencyError("engine.memory is unavailable.")
    content_dataset_id = str(dataset.get("dataset_id", "")).strip()
    if not content_dataset_id:
        raise ModelValidationError("Dataset has no immutable dataset_id.")
    dataset_version_id = _generated_version_id("dataset")
    record = memory_engine.save_training_dataset(
        dataset,
        identity=identity,
        version_id=dataset_version_id,
        metadata={
            "model_target_schema": MODEL_TARGET_SCHEMA,
            "content_dataset_id": content_dataset_id,
        },
    )
    version_id = _record_version_id(record)
    memory_engine.validate_artifact_version("dataset", version_id, identity=identity)
    memory_engine.approve_artifact_version(
        "dataset",
        version_id,
        identity=identity,
        reason="Validated autonomous WAIT/BUY/SELL and price-target dataset.",
    )
    return version_id


def _register_scaler_and_approve(
    scaler: Any,
    *,
    identity: Any,
    dataset_version_id: str,
) -> str:
    if memory_engine is None:
        raise ModelDependencyError("engine.memory is unavailable.")
    version_id = _generated_version_id("scaler")
    record = memory_engine.save_scaler_artifact(
        scaler,
        identity=identity,
        version_id=version_id,
        dataset_version_id=dataset_version_id,
        metadata={
            "model_target_schema": MODEL_TARGET_SCHEMA,
            "fit_scope": getattr(scaler, "fit_scope", None),
            "feature_schema_hash": getattr(scaler, "feature_schema_hash", None),
        },
    )
    resolved_id = _record_version_id(record)
    memory_engine.validate_artifact_version("scaler", resolved_id, identity=identity)
    memory_engine.approve_artifact_version(
        "scaler",
        resolved_id,
        identity=identity,
        reason="Validated train-only feature scaler for autonomous model training.",
    )
    return resolved_id


# ============================================================================
# MARKET TRAINING ENTRY POINT
# ============================================================================

def train_market(
    market: str,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[Any] = None,
    allow_heuristic_wait_training: bool = False,
    wait_sample_weight: float = 0.25,
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
) -> Dict[str, Any]:
    """Build, train, evaluate and register one autonomous customer TradingBot model."""
    pipeline_started = time.perf_counter()
    progress = (
        progress_callback
        if isinstance(progress_callback, _TrainingProgressReporter)
        else _TrainingProgressReporter(progress_callback)
    )
    current_stage = "A | TRAINING DATA PREPARATION"
    normalized_market = normalize_market(market)
    print(f"[TRAIN] Training pipeline started | market={normalized_market}", flush=True)

    try:
        resolved = _resolve_model_identity(
            normalized_market,
            identity=identity,
            user_id=user_id,
            strategy_id=strategy_id,
            tradingbot_id=tradingbot_id,
        )

        # PHASE A: Prepare or reuse the validated source data bundle.
        bundle, bundle_path = _load_data_bundle(
            normalized_market,
            resolved,
            progress_callback=progress,
        )
        progress(20, "Phase A | A8/8 BUNDLE READY", "Training Data Bundle is ready for dataset generation.")
        bundle_validation = bundle.get("validation", {})
        bundle_report = bundle.get("report", {})
        if not isinstance(bundle_validation, Mapping) or bundle_validation.get("valid") is not True:
            errors = bundle_validation.get("errors", []) if isinstance(bundle_validation, Mapping) else []
            raise ModelValidationError("Training Data Bundle is invalid: " + "; ".join(str(item) for item in errors))
        if not isinstance(bundle_report, Mapping) or bundle_report.get("ready_for_next_stage") is not True:
            issues = bundle_report.get("issues", []) if isinstance(bundle_report, Mapping) else []
            raise ModelValidationError(
                "Training Data Bundle is not ready for autonomous dataset generation: "
                + "; ".join(str(item) for item in issues)
            )

        # PHASE B: Build the combined Market, Price Action and User Profile dataset.
        current_stage = "B | COMBINED DATASET GENERATION"
        dataset = _build_autonomous_dataset(
            bundle,
            resolved,
            allow_heuristic_wait_training=allow_heuristic_wait_training,
            wait_sample_weight=wait_sample_weight,
            progress_callback=progress,
        )
        progress(40, "Phase B | B8/8 DATASET READY", "Combined training dataset is ready for model preparation.")

        # PHASE C AND D: Fit the scaler, initialize and train the neural model.
        current_stage = "C | MODEL PREPARATION"
        model, scaler, training_summary = train_model(
            dataset,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            progress_callback=progress,
        )

        # PHASE E: Register artifacts, save the checkpoint and validate it.
        current_stage = "E1-E3 | FINAL DATASET VALIDATION"
        dataset_validation = dataset.get("validation", {})
        if not isinstance(dataset_validation, Mapping) or dataset_validation.get("valid") is not True:
            errors = dataset_validation.get("errors", []) if isinstance(dataset_validation, Mapping) else []
            raise ModelValidationError(
                "Final dataset validation failed: " + "; ".join(str(item) for item in errors)
            )
        dataset_stats = dataset.get("stats", {})
        dataset_stats = dataset_stats if isinstance(dataset_stats, Mapping) else {}
        dataset_action_counts = dataset_stats.get("action_counts", {})
        if not isinstance(dataset_action_counts, Mapping):
            dataset_action_counts = {}

        print("[PHASE E] Artifact registration and checkpoint saving started.", flush=True)
        progress(90, "Phase E | E4/7 DATASET REGISTRATION", "Registering the validated immutable training dataset.")
        dataset_version_id = _register_dataset_and_approve(dataset, resolved)

        current_stage = "E4/7 | SCALER REGISTRATION"
        progress(92, "Phase E | E5/7 SCALER REGISTRATION", "Registering the train-only feature scaler.")
        scaler_version_id = _register_scaler_and_approve(
            scaler,
            identity=resolved,
            dataset_version_id=dataset_version_id,
        )

        current_stage = "E6/7 | MODEL CHECKPOINT SAVING"
        model_version_id = _generated_version_id("model")
        identity_payload = _identity_dict(resolved)
        feature_names = list(training_summary.get("feature_names", []))
        feature_schema_hash = str(training_summary.get("feature_schema_hash", "")).strip()
        if not feature_names or len(feature_names) != int(training_summary.get("input_size", 0)):
            raise ModelSchemaError("Training summary feature names do not match the trained model input size.")
        if not feature_schema_hash:
            raise ModelSchemaError("Training summary is missing the feature schema hash.")

        training_summary.update({
            "identity": identity_payload,
            "market": normalized_market,
            "input_timeframes": _dataset_timeframes(bundle),
            "input_size": len(feature_names),
            "feature_names": feature_names,
            "feature_order": feature_names,
            "feature_schema_hash": feature_schema_hash,
            "model_target_schema": MODEL_TARGET_SCHEMA,
            "model_format_version": MODEL_FORMAT_VERSION,
            "model_version_id": model_version_id,
            "dataset_version_id": dataset_version_id,
            "scaler_version_id": scaler_version_id,
            "source_bundle_schema_version": bundle.get("schema_version"),
            "source_bundle_created_at": bundle.get("created_at"),
            "source_bundle_filename": bundle_path.name,
            "inference_contract_version": 2,
            "production_ready": False,
        })

        progress(95, "Phase E | E6/7 MODEL CHECKPOINT SAVING", "Writing the trained model and its embedded Price Action contract.")
        saved_path = memory_engine.save_model(
            normalized_market,
            model,
            scaler,
            training_summary,
            identity=resolved,
            version_id=model_version_id,
            scaler_version_id=scaler_version_id,
            dataset_version_id=dataset_version_id,
            register_version=True,
            metadata={
                "model_target_schema": MODEL_TARGET_SCHEMA,
                "model_format_version": MODEL_FORMAT_VERSION,
                "feature_schema_hash": feature_schema_hash,
                "price_target_units": PRICE_TARGET_UNITS,
            },
        )
        saved_path = Path(saved_path).expanduser().resolve()
        if saved_path.suffix.lower() != ".pth":
            raise ModelSchemaError(f"Model checkpoint must use .pth format, received: {saved_path}")
        progress(97, "Phase E | E6/7 MODEL CHECKPOINT SAVING", "Model checkpoint was saved and registered.")

        current_stage = "E7/7 | CHECKPOINT VALIDATION"
        print("[PHASE E] Validating the saved .pth checkpoint.", flush=True)
        loaded_model, loaded_scaler, checkpoint = memory_engine.load_model(
            normalized_market,
            identity=resolved,
            version_id=model_version_id,
            require_approved=False,
        )
        if not isinstance(loaded_model, TradingMicroModel):
            raise ModelSchemaError("Saved checkpoint did not restore the expected TradingMicroModel class.")
        if int(getattr(loaded_model, "input_size", -1)) != len(feature_names):
            raise ModelSchemaError("Restored checkpoint input size does not match the training feature schema.")
        restored_names = tuple(getattr(loaded_scaler, "feature_names", ()) or ())
        if restored_names != tuple(feature_names):
            raise ModelSchemaError("Restored checkpoint scaler feature order does not match the training schema.")
        if str(checkpoint.get("model_version_id", "")) != model_version_id:
            raise ModelSchemaError("Restored checkpoint model version does not match the newly saved model.")
        if str(checkpoint.get("model_version_status", "")).strip().upper() != "DRAFT":
            raise ModelSchemaError("A newly trained model checkpoint must remain in DRAFT status.")
        if str(checkpoint.get("feature_schema_hash", "")) != feature_schema_hash:
            raise ModelSchemaError("Restored checkpoint feature schema hash does not match the training schema.")

        progress(99, "Phase E | E7/7 CHECKPOINT VALIDATION", "Checkpoint integrity, schema and DRAFT status are valid.")
        elapsed = time.perf_counter() - pipeline_started
        print(
            "[PHASE E] Completed | "
            f"dataset={dataset_version_id} | scaler={scaler_version_id} | "
            f"model={model_version_id} | status=DRAFT | elapsed={elapsed:.2f}s",
            flush=True,
        )
        progress(100, "Phase E | E7/7 FINALIZATION", "Training completed and the validated DRAFT checkpoint is ready.")
        print("[TRAIN] COMPLETED | 100% | STATUS: DRAFT", flush=True)

        return {
            "training": training_summary,
            "training_bundle": {"filename": bundle_path.name, "stored_in_runtime": True},
            "dataset": {
                "version_id": dataset_version_id,
                "content_dataset_id": dataset.get("dataset_id"),
                "sample_count": int(len(dataset.get("action_targets", []))),
                "feature_count": int(len(dataset.get("feature_names", []))),
                "target_counts": dict(dataset_action_counts),
            },
            "scaler": {
                "version_id": scaler_version_id,
                "fit_scope": scaler.fit_scope,
                "fit_sample_count": scaler.fit_sample_count,
                "method": scaler.method,
            },
            "model": {
                "identity": identity_payload,
                "market": normalized_market,
                "model_version_id": model_version_id,
                "model_path": str(saved_path),
                "model_filename": saved_path.name,
                "status": "DRAFT",
                "approval_required": True,
                "evaluation_required": True,
                "calibration_required": True,
                "production_ready": False,
                "approval_reason": (
                    "The autonomous model must pass multi-output evaluation and calibration "
                    "before production inference."
                ),
            },
        }

    except Exception as error:
        failure_stage = progress.last_stage or current_stage
        print(
            f"[TRAIN][ERROR] stage={failure_stage} | {type(error).__name__}: {error}",
            flush=True,
        )
        raise


# ============================================================================
# INFERENCE
# ============================================================================

def _action_probabilities_to_dict(probabilities: np.ndarray) -> Dict[str, float]:
    values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ModelValidationError("Action probabilities must contain three finite values.")
    return {name: float(values[index]) for name, index in ACTION_TO_INDEX.items()}


def predict_from_features(
    model: TradingMicroModel,
    scaler: Any,
    features: Any,
    *,
    feature_names: Optional[Sequence[str]] = None,
    confidence_threshold: float = DEFAULT_ACTION_CONFIDENCE_THRESHOLD,
    threshold: Optional[float] = None,
    reference_price: Optional[float] = None,
    atr: Optional[float] = None,
) -> Dict[str, Any]:
    """Predict an autonomous action and ATR-relative ENTRY/SL/TP parameters."""
    if not isinstance(model, TradingMicroModel):
        raise TypeError("model must be a TradingMicroModel instance.")
    selected_threshold = confidence_threshold if threshold is None else threshold
    threshold_value = _finite_float(selected_threshold, "confidence_threshold", minimum=0.0)
    if threshold_value > 1.0:
        raise ModelValidationError("confidence_threshold cannot exceed 1.0.")
    try:
        matrix = np.asarray(features, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ModelValidationError("Inference features must be numeric.") from error
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[0] != 1:
        raise ModelValidationError("Inference requires exactly one feature row.")
    if matrix.shape[1] != model.input_size:
        raise ModelSchemaError(
            f"Model expects {model.input_size} features, received {matrix.shape[1]}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ModelValidationError("Inference features contain NaN or infinite values.")
    if scaling_engine is None:
        raise ModelDependencyError("engine.scaling is unavailable.")
    expected_names = tuple(getattr(scaler, "feature_names", ()) or ())
    if expected_names and feature_names is None:
        raise ModelSchemaError("feature_names are required to verify the trained feature order.")
    scaled = scaling_engine.apply_scaler(matrix, scaler, feature_names=feature_names)
    model.eval()
    with torch.no_grad():
        output = model(torch.from_numpy(np.asarray(scaled, dtype=np.float32)))
        probabilities = output["action_probabilities"][0].cpu().numpy().astype(np.float64)
        price_parameters = output["price_parameters"][0].cpu().numpy().astype(np.float64)
        outcome_probability = float(output["outcome_probability"][0, 0].cpu().item())

    predicted_index = int(np.argmax(probabilities))
    predicted_action = INDEX_TO_ACTION[predicted_index]
    confidence = float(np.max(probabilities))
    action = predicted_action if confidence >= threshold_value else "WAIT"

    entry_offset = float(price_parameters[0])
    stop_distance = float(price_parameters[1])
    take_distance = float(price_parameters[2])
    stop_offset: Optional[float] = None
    take_offset: Optional[float] = None
    entry_price: Optional[float] = None
    stop_price: Optional[float] = None
    take_price: Optional[float] = None

    if action == "BUY":
        stop_offset = entry_offset - stop_distance
        take_offset = entry_offset + take_distance
    elif action == "SELL":
        stop_offset = entry_offset + stop_distance
        take_offset = entry_offset - take_distance

    reference_value = None if reference_price is None else _finite_float(reference_price, "reference_price", minimum=1e-12)
    atr_value = None if atr is None else _finite_float(atr, "atr", minimum=1e-12)
    if action in ("BUY", "SELL") and reference_value is not None and atr_value is not None:
        entry_price = reference_value + entry_offset * atr_value
        stop_price = reference_value + float(stop_offset) * atr_value
        take_price = reference_value + float(take_offset) * atr_value
        if min(entry_price, stop_price, take_price) <= 0.0:
            raise ModelValidationError("Predicted absolute trade prices must be positive.")
        if action == "BUY" and not stop_price < entry_price < take_price:
            raise ModelSchemaError("Predicted BUY levels do not satisfy SL < ENTRY < TP.")
        if action == "SELL" and not take_price < entry_price < stop_price:
            raise ModelSchemaError("Predicted SELL levels do not satisfy TP < ENTRY < SL.")

    return {
        "action": action,
        "predicted_action": predicted_action,
        "action_index": predicted_index,
        "action_probabilities": _action_probabilities_to_dict(probabilities),
        "confidence": confidence,
        "confidence_threshold": threshold_value,
        "price_target_units": PRICE_TARGET_UNITS,
        "price_parameterization": PRICE_PARAMETERIZATION,
        "entry_offset_atr": entry_offset if action in ("BUY", "SELL") else None,
        "stop_loss_distance_atr": stop_distance if action in ("BUY", "SELL") else None,
        "take_profit_distance_atr": take_distance if action in ("BUY", "SELL") else None,
        "entry_offset_from_reference_atr": entry_offset if action in ("BUY", "SELL") else None,
        "stop_loss_offset_atr": stop_offset,
        "take_profit_offset_atr": take_offset,
        "entry": entry_price,
        "stop_loss": stop_price,
        "take_profit": take_price,
        "reference_price": reference_value,
        "atr": atr_value,
        "tp_before_sl_probability": outcome_probability,
        "predicted_outcome": "TP_FIRST" if outcome_probability >= 0.5 else "SL_FIRST",
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "model_format_version": MODEL_FORMAT_VERSION,
        "calibration_status": "NOT_CALIBRATED",
    }


def predict_market(
    market: str,
    target_time: int,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[Any] = None,
    features: Optional[Any] = None,
    feature_names: Optional[Sequence[str]] = None,
    reference_price: Optional[float] = None,
    atr: Optional[float] = None,
    model_version_id: Optional[str] = None,
    confidence_threshold: float = DEFAULT_ACTION_CONFIDENCE_THRESHOLD,
    threshold: Optional[float] = None,
    require_approved: bool = True,
) -> Dict[str, Any]:
    """Load an autonomous model and predict from one market-only feature row."""
    normalized_market = normalize_market(market)
    resolved = _resolve_model_identity(
        normalized_market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    if features is None:
        raise ModelValidationError(
            "predict_market requires a market-only point-in-time feature row from engine.features."
        )
    if isinstance(features, Mapping):
        if feature_names is None and isinstance(features.get("feature_names"), Sequence):
            feature_names = features.get("feature_names")
        if reference_price is None:
            reference_price = features.get("reference_price", features.get("current_price"))
        if atr is None:
            atr = features.get("atr")
        features = features.get("features", features.get("feature_vector"))
        if features is None:
            raise ModelValidationError("Feature mapping must contain features or feature_vector.")
    if memory_engine is None:
        raise ModelDependencyError("engine.memory is unavailable.")
    model, scaler, checkpoint = memory_engine.load_model(
        normalized_market,
        identity=resolved,
        version_id=model_version_id,
        require_approved=require_approved,
    )
    summary = checkpoint.get("training_summary", {})
    target_schema = summary.get("model_target_schema", checkpoint.get("model_target_schema")) if isinstance(summary, Mapping) else checkpoint.get("model_target_schema")
    if str(target_schema or "").strip().upper() != MODEL_TARGET_SCHEMA:
        raise ModelSchemaError("Loaded checkpoint does not use the autonomous action/price target schema.")
    if not isinstance(model, TradingMicroModel):
        raise ModelSchemaError("Loaded checkpoint does not contain the expected autonomous model architecture.")
    prediction = predict_from_features(
        model,
        scaler,
        features,
        feature_names=feature_names,
        confidence_threshold=confidence_threshold,
        threshold=threshold,
        reference_price=reference_price,
        atr=atr,
    )
    prediction.update({
        "price_action_dictionary_version": summary.get("price_action_dictionary_version") if isinstance(summary, Mapping) else None,
        "price_action_schema_version": summary.get("price_action_schema_version") if isinstance(summary, Mapping) else None,
        "price_action_contract_sha256": summary.get("price_action_contract_sha256") if isinstance(summary, Mapping) else None,
        "market": normalized_market,
        "target_time": int(target_time),
        "predicted_at": int(target_time),
        "identity": _identity_dict(resolved),
        "model_version_id": checkpoint.get("model_version_id"),
        "dataset_version_id": checkpoint.get("dataset_version_id"),
        "scaler_version_id": checkpoint.get("scaler_version_id"),
        "format_version": checkpoint.get("format_version"),
    })
    return prediction


# ============================================================================
# MODEL INFORMATION
# ============================================================================

def show_model_info(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[Any] = None,
) -> Dict[str, Any]:
    """Return metadata for the approved autonomous model assigned to one bot."""
    normalized_market = normalize_market(market)
    resolved = _resolve_model_identity(
        normalized_market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    if memory_engine is None:
        raise ModelDependencyError("engine.memory is unavailable.")
    model, scaler, checkpoint = memory_engine.load_model(normalized_market, identity=resolved)
    summary = checkpoint.get("training_summary", {})
    if not isinstance(summary, Mapping):
        summary = {}
    result = {
        "identity": _identity_dict(resolved),
        "market": normalized_market,
        "path": str(checkpoint.get("loaded_from", memory_engine.model_path(normalized_market, identity=resolved))),
        "input_features": int(model.input_size),
        "hidden_sizes": list(model.hidden_sizes),
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "model_format_version": MODEL_FORMAT_VERSION,
        "action_classes": list(ACTION_CLASSES),
        "price_target_fields": list(PRICE_TARGET_FIELDS),
        "price_target_units": PRICE_TARGET_UNITS,
        "dataset_version_id": checkpoint.get("dataset_version_id"),
        "scaler_version_id": checkpoint.get("scaler_version_id"),
        "model_version_id": checkpoint.get("model_version_id"),
        "scaler_feature_count": int(getattr(scaler, "feature_count", len(np.asarray(scaler.mean).reshape(-1)))),
        "trained_at": checkpoint.get("trained_at"),
        "format_version": checkpoint.get("format_version"),
        "price_action_dictionary_version": summary.get("price_action_dictionary_version"),
        "price_action_schema_version": summary.get("price_action_schema_version"),
        "price_action_contract_sha256": summary.get("price_action_contract_sha256"),
        "user_profile_schema": dict(summary.get("user_profile_schema", {})) if isinstance(summary.get("user_profile_schema"), Mapping) else {},
        "user_profile_snapshot": dict(summary.get("user_profile_snapshot", {})) if isinstance(summary.get("user_profile_snapshot"), Mapping) else {},
        "training_summary": dict(summary),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return result


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def _add_identity_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--user-id", type=str, default=None)
    parser.add_argument("--strategy-id", type=str, default=None)
    parser.add_argument("--tradingbot-id", type=str, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train, inspect and query Spectline autonomous multi-output trading models."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train an autonomous TradingBot model.")
    train_parser.add_argument("market", type=str)
    train_parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    train_parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    train_parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    train_parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    train_parser.add_argument("--allow-heuristic-wait-training", action="store_true")
    train_parser.add_argument("--wait-sample-weight", type=float, default=0.25)
    _add_identity_arguments(train_parser)

    info_parser = subparsers.add_parser("info", help="Show the approved autonomous model checkpoint.")
    info_parser.add_argument("market", type=str)
    _add_identity_arguments(info_parser)

    predict_parser = subparsers.add_parser("predict", help="Predict from a saved NumPy market feature row.")
    predict_parser.add_argument("market", type=str)
    predict_parser.add_argument("time", type=str)
    predict_parser.add_argument("--features-file", type=str, required=True)
    predict_parser.add_argument("--feature-names-file", type=str, default=None)
    predict_parser.add_argument("--reference-price", type=float, default=None)
    predict_parser.add_argument("--atr", type=float, default=None)
    predict_parser.add_argument("--confidence-threshold", type=float, default=DEFAULT_ACTION_CONFIDENCE_THRESHOLD)
    _add_identity_arguments(predict_parser)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    set_seed(SEED)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        identity_args = {
            "user_id": args.user_id,
            "strategy_id": args.strategy_id,
            "tradingbot_id": args.tradingbot_id,
        }
        if args.command == "train":
            result = train_market(
                market=args.market,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                allow_heuristic_wait_training=args.allow_heuristic_wait_training,
                wait_sample_weight=args.wait_sample_weight,
                **identity_args,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
            return 0
        if args.command == "info":
            show_model_info(args.market, **identity_args)
            return 0
        if args.command == "predict":
            try:
                target_time = int(float(args.time))
            except (TypeError, ValueError, OverflowError):
                parsed = datetime.fromisoformat(str(args.time).replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                target_time = int(parsed.timestamp())
            feature_row = np.load(Path(args.features_file).expanduser(), allow_pickle=False)
            names = None
            if args.feature_names_file:
                loaded_names = np.load(Path(args.feature_names_file).expanduser(), allow_pickle=False)
                names = [str(item) for item in np.asarray(loaded_names).reshape(-1).tolist()]
            result = predict_market(
                market=args.market,
                target_time=target_time,
                features=feature_row,
                feature_names=names,
                reference_price=args.reference_price,
                atr=args.atr,
                confidence_threshold=args.confidence_threshold,
                **identity_args,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
            return 0
        parser.error(f"Unknown command: {args.command}")
    except Exception as error:
        print(f"[AI ERROR] {error}")
        return 1
    return 0


# ============================================================================
# PUBLIC EXPORTS
# ============================================================================

__all__ = [
    "DEFAULT_TRAIN_DEVICE",
    "_resolve_training_device",
    "MODEL_FORMAT_VERSION",
    "MODEL_TARGET_SCHEMA",
    "DATASET_TARGET_NAME",
    "COMBINED_FEATURE_SCHEMA_KIND",
    "USER_PROFILE_CUTOFF_POLICY",
    "USER_PROFILE_FEATURE_SCOPE",
    "ACTION_CLASSES",
    "ACTION_TO_INDEX",
    "INDEX_TO_ACTION",
    "PRICE_TARGET_FIELDS",
    "PRICE_TARGET_UNITS",
    "PRICE_PARAMETERIZATION",
    "OUTCOME_TARGET_NAME",
    "DEFAULT_HIDDEN_SIZES",
    "DEFAULT_CLASSIFICATION_THRESHOLD",
    "DEFAULT_ACTION_CONFIDENCE_THRESHOLD",
    "TradingMicroModel",
    "ModelError",
    "ModelValidationError",
    "ModelDependencyError",
    "ModelSchemaError",
    "set_seed",
    "compute_loss",
    "masked_smooth_l1",
    "train_model",
    "train_market",
    "predict_from_features",
    "predict_market",
    "show_model_info",
    "build_parser",
    "main",
]
