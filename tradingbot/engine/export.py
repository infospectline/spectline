"""Export trained Spectline models to MT5-compatible ONNX artifacts."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import copy
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as torch_functional


# ============================================================================
# MODULE DEPENDENCIES
# ============================================================================

try:
    from . import memory as memory_engine
    from . import model as model_engine
    from . import settings as settings_engine
except ImportError:
    try:
        from engine import memory as memory_engine
        from engine import model as model_engine
        from engine import settings as settings_engine
    except ImportError as error:
        raise ImportError(
            "The Spectline engine modules could not be imported."
        ) from error


# ============================================================================
# EXPORT CONFIGURATION
# ============================================================================

EXPORT_FORMAT_VERSION = 1
DEFAULT_ONNX_OPSET = 17
DEFAULT_BATCH_SIZE = 1
DEFAULT_ARTIFACT_DIRECTORY = "ARTIFACTS"
DEFAULT_CONFIGURATION_FILENAME = "configurations.json"
DEFAULT_MANUAL_FILENAME = "manual.txt"
MANUAL_TEMPLATE_FILENAME = "manual_template.txt"
DEFAULT_EXPORT_VALIDATION_RTOL = 1e-4
DEFAULT_EXPORT_VALIDATION_ATOL = 1e-5

_SAFE_MODEL_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,123}\.pth$", re.IGNORECASE)
_SAFE_ARTIFACT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,123}$")
_VALID_DAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
_VALID_DISTANCE_UNITS = ("pips", "points", "ticks")
_VALID_LOSS_LIMIT_MODES = ("amount", "percent")

DEFAULT_CONFIGURATION: Dict[str, Any] = {
    "account_currency": "EUR",
    "distance_unit": "pips",
    "loss_limit_mode": "amount",
    "trading_hours_enabled": True,
    "trading_hours": "08:00-20:00",
    "trading_days": ["MON", "TUE", "WED", "THU", "FRI"],
    "trading_timezone": "Europe/Bratislava",
    "risk_percent_per_trade": 1.0,
    "max_daily_loss": 200.0,
    "total_max_loss": 1000.0,
    "max_consecutive_losses": 3,
    "max_open_trades": 3,
    "max_lot_size": 1.0,
    "allow_trading_during_news": False,
    "pause_news_minutes_before": 60,
    "pause_news_minutes_after": 60,
    "allow_high_volatility": False,
    "allow_wide_spread": False,
    "max_spread": 2.5,
    "break_even_enabled": True,
    "break_even_trigger_distance": 20.0,
    "break_even_offset_distance": 1.0,
    "trailing_stop_enabled": True,
    "trailing_stop_distance": 15.0,
    "trailing_stop_step": 5.0,
    "max_slippage": 1.0,
}

# Kept for compatibility with the existing AI facade.
# Full user-facing explanations are shipped in manual.txt.
CONFIGURATION_COMMENTS: Dict[str, Any] = {}

# ============================================================================
# ERRORS
# ============================================================================

class ExportError(RuntimeError):
    """Base exception for model export operations."""


class ExportValidationError(ExportError, ValueError):
    """Raised when export inputs or configuration values are invalid."""


class ExportDependencyError(ExportError, ImportError):
    """Raised when an ONNX export or validation dependency is unavailable."""


class ExportIntegrityError(ExportError):
    """Raised when the exported model fails an integrity or parity check."""


# ============================================================================
# CONFIGURATION HELPERS
# ============================================================================

def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _require_number(
    value: Any,
    name: str,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    if not _is_finite_number(value):
        raise ExportValidationError(f"{name} must be a finite number.")
    normalized = float(value)
    if minimum is not None and normalized < minimum:
        raise ExportValidationError(f"{name} must be at least {minimum}.")
    if maximum is not None and normalized > maximum:
        raise ExportValidationError(f"{name} must not exceed {maximum}.")
    return normalized


def _require_integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ExportValidationError(f"{name} must be an integer.")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ExportValidationError(f"{name} must be an integer.") from error
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric < minimum:
        raise ExportValidationError(f"{name} must be an integer of at least {minimum}.")
    return int(numeric)


def _require_boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ExportValidationError(f"{name} must be true or false.")
    return value


def _merge_configuration(
    base: Dict[str, Any],
    overrides: Mapping[str, Any],
) -> Dict[str, Any]:
    """Apply flat user overrides while rejecting unknown configuration fields."""
    if not isinstance(overrides, Mapping):
        raise ExportValidationError("configuration must be a mapping.")

    for key, value in overrides.items():
        if not isinstance(key, str) or key not in base:
            raise ExportValidationError(f"Unknown configuration field {key!r}.")

        if key == "trading_days":
            if not isinstance(value, (list, tuple)):
                raise ExportValidationError("trading_days must be an array.")
            base[key] = copy.deepcopy(list(value))
        else:
            base[key] = copy.deepcopy(value)

    return base


def _validate_time_range(value: Any) -> str:
    """Validate a daily trading time range in 24-hour HH:MM-HH:MM format."""
    if not isinstance(value, str):
        raise ExportValidationError(
            "trading_hours must use HH:MM-HH:MM format."
        )

    normalized = value.strip()
    match = re.fullmatch(
        r"((?:[01]\d|2[0-3]):[0-5]\d)-((?:[01]\d|2[0-3]):[0-5]\d)",
        normalized,
    )
    if not match:
        raise ExportValidationError(
            "trading_hours must use 24-hour HH:MM-HH:MM format."
        )

    start_time, end_time = match.groups()
    if start_time == end_time and start_time != "00:00":
        raise ExportValidationError(
            "Use 00:00-00:00 for a full-day trading session."
        )

    return normalized


def _validate_configuration(configuration: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize every user-editable configuration value."""
    currency = configuration.get("account_currency")
    if (
        not isinstance(currency, str)
        or not re.fullmatch(r"[A-Za-z]{3}", currency.strip())
    ):
        raise ExportValidationError(
            "account_currency must be a three-letter currency code."
        )
    configuration["account_currency"] = currency.strip().upper()

    distance_unit = configuration.get("distance_unit")
    if not isinstance(distance_unit, str):
        raise ExportValidationError(
            "distance_unit must be one of: " + ", ".join(_VALID_DISTANCE_UNITS) + "."
        )
    distance_unit = distance_unit.strip().lower()
    if distance_unit not in _VALID_DISTANCE_UNITS:
        raise ExportValidationError(
            "distance_unit must be one of: " + ", ".join(_VALID_DISTANCE_UNITS) + "."
        )
    configuration["distance_unit"] = distance_unit

    loss_limit_mode = configuration.get("loss_limit_mode")
    if not isinstance(loss_limit_mode, str):
        raise ExportValidationError(
            "loss_limit_mode must be one of: " + ", ".join(_VALID_LOSS_LIMIT_MODES) + "."
        )
    loss_limit_mode = loss_limit_mode.strip().lower()
    if loss_limit_mode not in _VALID_LOSS_LIMIT_MODES:
        raise ExportValidationError(
            "loss_limit_mode must be one of: " + ", ".join(_VALID_LOSS_LIMIT_MODES) + "."
        )
    configuration["loss_limit_mode"] = loss_limit_mode

    configuration["trading_hours_enabled"] = _require_boolean(
        configuration["trading_hours_enabled"],
        "trading_hours_enabled",
    )
    configuration["trading_hours"] = _validate_time_range(
        configuration["trading_hours"]
    )

    days = configuration.get("trading_days")
    if (
        not isinstance(days, list)
        or not days
        or any(not isinstance(day, str) or day not in _VALID_DAYS for day in days)
    ):
        raise ExportValidationError(
            "trading_days must contain at least one valid day code: "
            + ", ".join(_VALID_DAYS)
            + "."
        )
    if len(set(days)) != len(days):
        raise ExportValidationError("trading_days must not contain duplicate days.")
    configuration["trading_days"] = list(days)

    timezone_name = configuration.get("trading_timezone")
    if (
        not isinstance(timezone_name, str)
        or not timezone_name.strip()
        or len(timezone_name.strip()) > 64
    ):
        raise ExportValidationError(
            "trading_timezone must be a non-empty timezone name."
        )
    configuration["trading_timezone"] = timezone_name.strip()

    configuration["risk_percent_per_trade"] = _require_number(
        configuration["risk_percent_per_trade"],
        "risk_percent_per_trade",
        minimum=0.000001,
        maximum=100.0,
    )

    loss_maximum = 100.0 if loss_limit_mode == "percent" else None
    configuration["max_daily_loss"] = _require_number(
        configuration["max_daily_loss"],
        "max_daily_loss",
        minimum=0.000001,
        maximum=loss_maximum,
    )
    configuration["total_max_loss"] = _require_number(
        configuration["total_max_loss"],
        "total_max_loss",
        minimum=0.000001,
        maximum=loss_maximum,
    )

    configuration["max_consecutive_losses"] = _require_integer(
        configuration["max_consecutive_losses"],
        "max_consecutive_losses",
        minimum=1,
    )
    configuration["max_open_trades"] = _require_integer(
        configuration["max_open_trades"],
        "max_open_trades",
        minimum=1,
    )
    configuration["max_lot_size"] = _require_number(
        configuration["max_lot_size"],
        "max_lot_size",
        minimum=0.00000001,
    )

    boolean_fields = (
        "allow_trading_during_news",
        "allow_high_volatility",
        "allow_wide_spread",
        "break_even_enabled",
        "trailing_stop_enabled",
    )
    for field_name in boolean_fields:
        configuration[field_name] = _require_boolean(
            configuration[field_name],
            field_name,
        )

    configuration["pause_news_minutes_before"] = _require_integer(
        configuration["pause_news_minutes_before"],
        "pause_news_minutes_before",
        minimum=0,
    )
    configuration["pause_news_minutes_after"] = _require_integer(
        configuration["pause_news_minutes_after"],
        "pause_news_minutes_after",
        minimum=0,
    )

    distance_fields = (
        "max_spread",
        "break_even_trigger_distance",
        "break_even_offset_distance",
        "trailing_stop_distance",
        "trailing_stop_step",
        "max_slippage",
    )
    for field_name in distance_fields:
        configuration[field_name] = _require_number(
            configuration[field_name],
            field_name,
            minimum=0.0,
        )

    return configuration


def build_default_configuration(
    *,
    model_metadata: Optional[Mapping[str, Any]] = None,
    configuration: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the flat, user-editable configurations.json payload.

    model_metadata is accepted for backwards compatibility, but technical
    model metadata is stored inside the ONNX file and is never added to JSON.
    """
    result = copy.deepcopy(DEFAULT_CONFIGURATION)
    if configuration is not None:
        result = _merge_configuration(result, configuration)
    return _validate_configuration(result)

# ============================================================================
# MODEL INPUT AND OUTPUT CONTRACT
# ============================================================================

class _OnnxInferenceModule(nn.Module):
    """Expose raw features and all required inference heads as ONNX tensors."""

    def __init__(self, model: nn.Module, scaler: Any) -> None:
        super().__init__()
        self.model = model.eval()
        self.register_buffer(
            "feature_mean",
            torch.as_tensor(np.asarray(scaler.mean, dtype=np.float32).copy()),
        )
        self.register_buffer(
            "feature_std",
            torch.as_tensor(np.asarray(scaler.std, dtype=np.float32).copy()),
        )
        self.register_buffer(
            "passthrough_mask",
            torch.as_tensor(np.asarray(scaler.passthrough_mask, dtype=np.bool_).copy()),
        )
        self.clip_value = None if scaler.clip_value is None else float(scaler.clip_value)
        self.minimum_price_distance_atr = float(model_engine.MIN_PRICE_DISTANCE_ATR)

    def forward(self, raw_features: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        scaled_features = (raw_features - self.feature_mean) / self.feature_std
        if self.clip_value is not None:
            clipped_features = torch.clamp(
                scaled_features,
                min=-self.clip_value,
                max=self.clip_value,
            )
            scaled_features = torch.where(
                self.passthrough_mask,
                raw_features,
                clipped_features,
            )
        else:
            scaled_features = torch.where(
                self.passthrough_mask,
                raw_features,
                scaled_features,
            )

        latent = self.model.backbone(scaled_features)
        action_logits = self.model.action_head(latent)
        action_probabilities = torch.softmax(action_logits, dim=1)

        raw_price_parameters = self.model.price_head(latent)
        entry_offset = raw_price_parameters[:, 0:1]
        stop_loss_distance = (
            torch_functional.softplus(raw_price_parameters[:, 1:2])
            + self.minimum_price_distance_atr
        )
        take_profit_distance = (
            torch_functional.softplus(raw_price_parameters[:, 2:3])
            + self.minimum_price_distance_atr
        )
        price_parameters = torch.cat(
            (entry_offset, stop_loss_distance, take_profit_distance),
            dim=1,
        )
        outcome_probability = torch.sigmoid(self.model.outcome_head(latent))
        return action_probabilities, price_parameters, outcome_probability


# ============================================================================
# EXPORT HELPERS
# ============================================================================

def _require_onnx_dependencies() -> Tuple[Any, Any]:
    try:
        import onnx
        import onnxruntime
    except ImportError as error:
        raise ExportDependencyError(
            "ONNX export requires onnx, onnxscript and onnxruntime. Install the project requirements first."
        ) from error
    return onnx, onnxruntime


def _validate_model_filename(model_filename: str) -> str:
    if not isinstance(model_filename, str):
        raise ExportValidationError("model_filename must be a .pth filename.")
    normalized = model_filename.strip()
    if normalized != model_filename or not _SAFE_MODEL_FILENAME.fullmatch(normalized):
        raise ExportValidationError("model_filename must be a safe .pth filename without a directory path.")
    return normalized


def _artifact_name(model_filename: str) -> str:
    stem = Path(model_filename).stem
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not normalized or not _SAFE_ARTIFACT_NAME.fullmatch(normalized):
        raise ExportValidationError("The selected model name cannot be used as an artifact directory.")
    return normalized


def _resolve_artifact_root(output_root: Optional[Path | str]) -> Path:
    if output_root is None:
        if bool(settings_engine.WEB_MODE):
            raise ExportValidationError(
                "WEB_MODE requires an explicit temporary output_root supplied by the backend."
            )
        root = Path(settings_engine.ENGINE_ROOT).parent / DEFAULT_ARTIFACT_DIRECTORY
    else:
        root = Path(output_root).expanduser()
    try:
        return root.resolve()
    except OSError as error:
        raise ExportValidationError("The export output directory could not be resolved.") from error


def _validate_model_contract(
    model: nn.Module,
    scaler: Any,
    checkpoint: Mapping[str, Any],
) -> Tuple[int, Tuple[str, ...], str]:
    input_size = int(getattr(model, "input_size", 0))
    if input_size <= 0:
        raise ExportIntegrityError("The selected model has an invalid input size.")

    feature_names = tuple(str(item).strip() for item in checkpoint.get("feature_names", ()))
    if len(feature_names) != input_size or any(not item for item in feature_names):
        raise ExportIntegrityError("The checkpoint feature order does not match the model input size.")
    if len(set(feature_names)) != len(feature_names):
        raise ExportIntegrityError("The checkpoint contains duplicate feature names.")

    scaler_mean = np.asarray(getattr(scaler, "mean", []), dtype=np.float64).reshape(-1)
    scaler_std = np.asarray(getattr(scaler, "std", []), dtype=np.float64).reshape(-1)
    passthrough_mask = np.asarray(getattr(scaler, "passthrough_mask", []), dtype=bool).reshape(-1)
    if scaler_mean.size != input_size or scaler_std.size != input_size or passthrough_mask.size != input_size:
        raise ExportIntegrityError("The embedded scaler dimensions do not match the model input size.")
    if not np.all(np.isfinite(scaler_mean)) or not np.all(np.isfinite(scaler_std)):
        raise ExportIntegrityError("The embedded scaler contains non-finite statistics.")
    if np.any(scaler_std <= 0.0):
        raise ExportIntegrityError("The embedded scaler contains non-positive scale values.")

    expected_hash = str(checkpoint.get("feature_schema_hash", "")).strip().lower()
    actual_hash = model_engine._feature_schema_hash(feature_names)
    if not expected_hash or expected_hash != actual_hash:
        raise ExportIntegrityError("The checkpoint feature schema hash is missing or invalid.")
    scaler_names = tuple(getattr(scaler, "feature_names", ()) or ())
    if scaler_names != feature_names:
        raise ExportIntegrityError("The scaler feature order does not match the model feature order.")

    target_schema = str(checkpoint.get("model_target_schema", "")).strip().upper()
    if target_schema != model_engine.MODEL_TARGET_SCHEMA:
        raise ExportIntegrityError("The selected model does not use the supported autonomous target schema.")

    if int(checkpoint.get("model_format_version", checkpoint.get("format_version", -1))) != model_engine.MODEL_FORMAT_VERSION:
        raise ExportIntegrityError("The selected model format version is not supported by this exporter.")

    return input_size, feature_names, actual_hash

def _build_validation_inputs(
    scaler: Any,
    input_size: int,
) -> Tuple[Tuple[str, Tensor], ...]:
    """Build deterministic raw-feature inputs covering scaler behavior."""
    mean = np.asarray(scaler.mean, dtype=np.float64).reshape(-1)
    std = np.asarray(scaler.std, dtype=np.float64).reshape(-1)
    passthrough_mask = np.asarray(
        scaler.passthrough_mask,
        dtype=bool,
    ).reshape(-1)

    if (
        mean.size != input_size
        or std.size != input_size
        or passthrough_mask.size != input_size
    ):
        raise ExportIntegrityError(
            "Validation inputs do not match the model feature dimensions."
        )

    zero_values = np.zeros(input_size, dtype=np.float64)
    center_values = mean.copy()

    positive_values = mean + std
    positive_values[passthrough_mask] = 1.0

    negative_values = mean - std
    negative_values[passthrough_mask] = 0.0

    cases = [
        ("zeros", zero_values),
        ("scaler_center", center_values),
        ("one_std_above_center", positive_values),
        ("one_std_below_center", negative_values),
    ]

    clip_value = getattr(scaler, "clip_value", None)
    if clip_value is not None:
        clip_distance = float(clip_value) + 1.0

        upper_values = mean + (std * clip_distance)
        upper_values[passthrough_mask] = 1.0

        lower_values = mean - (std * clip_distance)
        lower_values[passthrough_mask] = 0.0

        cases.extend(
            (
                ("above_scaler_clip", upper_values),
                ("below_scaler_clip", lower_values),
            )
        )

    validation_cases = []

    for case_name, values in cases:
        matrix = np.asarray(
            values,
            dtype=np.float32,
        ).reshape(1, input_size)

        if not np.all(np.isfinite(matrix)):
            raise ExportIntegrityError(
                f"The {case_name!r} validation input contains non-finite values."
            )

        validation_cases.append(
            (case_name, torch.from_numpy(matrix.copy()))
        )

    return tuple(validation_cases)


def _build_model_metadata(
    *,
    market: str,
    model_filename: str,
    checkpoint: Mapping[str, Any],
    input_size: int,
    feature_names: Sequence[str],
    feature_schema_hash: str,
) -> Dict[str, Any]:
    return {
        "export_format_version": EXPORT_FORMAT_VERSION,
        "source_file": model_filename,
        "market": str(market).strip().upper(),
        "model_version_id": checkpoint.get("model_version_id"),
        "model_status": checkpoint.get("model_version_status"),
        "model_target_schema": model_engine.MODEL_TARGET_SCHEMA,
        "model_format_version": model_engine.MODEL_FORMAT_VERSION,
        "input": {
            "name": "features",
            "dtype": "float32",
            "shape": [DEFAULT_BATCH_SIZE, int(input_size)],
            "feature_count": int(input_size),
            "feature_order": list(feature_names),
            "feature_schema_hash": feature_schema_hash,
            "input_values": "RAW_FEATURES",
            "scaling_included": True,
        },
        "outputs": {
            "action_probabilities": {
                "name": "action_probabilities",
                "shape": [DEFAULT_BATCH_SIZE, len(model_engine.ACTION_CLASSES)],
                "class_order": list(model_engine.ACTION_CLASSES),
            },
            "price_parameters": {
                "name": "price_parameters",
                "shape": [DEFAULT_BATCH_SIZE, len(model_engine.PRICE_TARGET_FIELDS)],
                "value_order": ["entry_offset", "stop_loss_distance", "take_profit_distance"],
                "target_fields": list(model_engine.PRICE_TARGET_FIELDS),
                "units": model_engine.PRICE_TARGET_UNITS,
                "parameterization": model_engine.PRICE_PARAMETERIZATION,
            },
            "tp_before_sl_probability": {
                "name": "tp_before_sl_probability",
                "shape": [DEFAULT_BATCH_SIZE, 1],
                "target": model_engine.OUTCOME_TARGET_NAME,
            },
        },
        "action_classes": list(model_engine.ACTION_CLASSES),
        "action_confidence_threshold": float(
            checkpoint.get("action_confidence_threshold", model_engine.DEFAULT_ACTION_CONFIDENCE_THRESHOLD)
        ),
        "timeframes": list(checkpoint.get("timeframes", ())),
        "lookback_by_timeframe": dict(checkpoint.get("lookback_by_timeframe", {})),
        "price_target_units": model_engine.PRICE_TARGET_UNITS,
    }


def _write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ExportValidationError("The export configuration contains a non-JSON value.") from error
    with path.open("w", encoding="utf-8", newline="\n") as file_handle:
        file_handle.write(serialized)
        file_handle.write("\n")
        file_handle.flush()
        os.fsync(file_handle.fileno())


def _write_manual_file(path: Path) -> None:
    """Write the human-readable manual from the engine template."""
    template_path = Path(__file__).resolve().with_name(MANUAL_TEMPLATE_FILENAME)

    if not template_path.is_file():
        raise ExportDependencyError(
            f"The manual template is missing: {template_path.name}"
        )

    try:
        manual_text = template_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ExportError(
            f"The manual template could not be read: {error}"
        ) from error

    if not manual_text.strip():
        raise ExportIntegrityError("The manual template is empty.")

    with path.open("w", encoding="utf-8", newline="\n") as file_handle:
        file_handle.write(manual_text.rstrip() + "\n")
        file_handle.flush()
        os.fsync(file_handle.fileno())

def _report_export_progress(
    progress_callback: Optional[Callable[[int, str], None]],
    progress: int,
    phase: str,
) -> None:
    """Forward export progress to the backend without generating UI notifications."""
    if progress_callback is None:
        return

    if not callable(progress_callback):
        raise ExportValidationError(
            "progress_callback must be callable."
        )

    normalized_progress = max(
        0,
        min(99, int(progress)),
    )

    progress_callback(
        normalized_progress,
        str(phase),
    )


def _embed_onnx_metadata(
    onnx_path: Path,
    onnx_module: Any,
    metadata: Mapping[str, Any],
) -> None:
    """Keep technical model metadata inside ONNX, not in user configuration JSON."""
    try:
        onnx_model = onnx_module.load(
            str(onnx_path),
            load_external_data=True,
        )

        properties = {
            "spectline.model_metadata": json.dumps(
                metadata,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ),
            "spectline.feature_order": json.dumps(
                metadata["input"]["feature_order"],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "spectline.feature_schema_hash": str(
                metadata["input"]["feature_schema_hash"]
            ),
            "spectline.scaling_included": "true",
            "spectline.input_name": "features",
            "spectline.output_names": json.dumps(
                [
                    "action_probabilities",
                    "price_parameters",
                    "tp_before_sl_probability",
                    ],
                separators=(",", ":"),
            ),
        }

        del onnx_model.metadata_props[:]
        for key, value in properties.items():
            entry = onnx_model.metadata_props.add()
            entry.key = key
            entry.value = str(value)

        onnx_module.save_model(
            onnx_model,
            str(onnx_path),
            save_as_external_data=False,
        )

    except ExportError:
        raise
    except Exception as error:
        raise ExportIntegrityError(
            f"Technical metadata could not be embedded in the ONNX model: {error}"
        ) from error



def _validate_onnx_export(
    onnx_path: Path,
    onnx_module: Any,
    onnxruntime_module: Any,
    wrapper: nn.Module,
    validation_cases: Sequence[Tuple[str, Tensor]],
    expected_opset: int,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    try:
        if not validation_cases:
            raise ExportIntegrityError(
                "At least one ONNX validation input is required."
            )

        onnx_model = onnx_module.load(
            str(onnx_path),
            load_external_data=True,
        )
        onnx_module.checker.check_model(onnx_model)

        opset_imports = {
            str(item.domain or "ai.onnx"): int(item.version)
            for item in onnx_model.opset_import
        }

        actual_opset = opset_imports.get("ai.onnx")

        if actual_opset != int(expected_opset):
            raise ExportIntegrityError(
                "The exported ONNX opset does not match the requested version: "
                f"expected {int(expected_opset)}, received {actual_opset}."
            )

        session = onnxruntime_module.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )

        actual_input_names = [
            item.name for item in session.get_inputs()
        ]

        expected_output_names = [
            "action_probabilities",
            "price_parameters",
            "tp_before_sl_probability",
        ]

        if actual_input_names != ["features"]:
            raise ExportIntegrityError(
                "The ONNX file has an unexpected input tensor contract."
            )

        actual_output_names = [
            item.name for item in session.get_outputs()
        ]

        if actual_output_names != expected_output_names:
            raise ExportIntegrityError(
                "The ONNX file has an unexpected output tensor contract."
            )

        output_shapes = None

        max_absolute_errors = {
            name: 0.0 for name in expected_output_names
        }

        for case_index, (case_name, case_input) in enumerate(validation_cases):

            if not isinstance(case_input, Tensor):
                raise ExportIntegrityError(
                    f"The {case_name!r} validation input is not a PyTorch tensor."
                )

            torch_input = case_input.detach().to(
                device="cpu",
                dtype=torch.float32,
            ).contiguous()

            if (
                torch_input.ndim != 2
                or torch_input.shape[0] != DEFAULT_BATCH_SIZE
            ):
                raise ExportIntegrityError(
                    f"The {case_name!r} validation input has an unexpected batch shape."
                )

            if not bool(torch.isfinite(torch_input).all()):
                raise ExportIntegrityError(
                    f"The {case_name!r} validation input contains non-finite values."
                )

            with torch.inference_mode():
                torch_outputs = wrapper(torch_input)

            runtime_outputs = session.run(
                expected_output_names,
                {
                    "features": torch_input.numpy().astype(
                        np.float32,
                        copy=False,
                    )
                },
            )

            if (
                len(torch_outputs) != len(expected_output_names)
                or len(runtime_outputs) != len(expected_output_names)
            ):
                raise ExportIntegrityError(
                    f"The {case_name!r} validation returned an unexpected output count."
                )

            case_output_shapes = []

            for name, torch_output, runtime_output in zip(
                expected_output_names,
                torch_outputs,
                runtime_outputs,
            ):
                expected = torch_output.detach().cpu().numpy()
                actual = np.asarray(runtime_output)

                if actual.shape != expected.shape:
                    raise ExportIntegrityError(
                        f"ONNX output {name!r} has an unexpected shape for {case_name!r}."
                    )

                if not np.all(np.isfinite(expected)):
                    raise ExportIntegrityError(
                        f"The PyTorch output {name!r} contains non-finite values for {case_name!r}."
                    )

                if not np.all(np.isfinite(actual)):
                    raise ExportIntegrityError(
                        f"The ONNX output {name!r} contains non-finite values for {case_name!r}."
                    )

                absolute_error = float(
                    np.max(np.abs(expected - actual))
                )

                max_absolute_errors[name] = max(
                    max_absolute_errors[name],
                    absolute_error,
                )

                if not np.allclose(
                    expected,
                    actual,
                    rtol=DEFAULT_EXPORT_VALIDATION_RTOL,
                    atol=DEFAULT_EXPORT_VALIDATION_ATOL,
                ):
                    raise ExportIntegrityError(
                        f"ONNX output {name!r} does not match the PyTorch model "
                        f"for validation case {case_name!r}."
                    )

                case_output_shapes.append(
                    list(actual.shape)
                )

            if output_shapes is None:
                output_shapes = case_output_shapes

            elif case_output_shapes != output_shapes:
                raise ExportIntegrityError(
                    f"The ONNX output shapes changed for validation case {case_name!r}."
                )

            validation_progress = 55 + int(
                round(
                    ((case_index + 1) / len(validation_cases)) * 30
                )
            )

            _report_export_progress(
                progress_callback,
                validation_progress,
                f"ONNX validation {case_index + 1}/{len(validation_cases)}",
            )

        return {
            "valid": True,
            "onnx_ir_version": int(onnx_model.ir_version),
            "opset_version": int(actual_opset),
            "opset_imports": opset_imports,
            "input_name": "features",
            "input_shape": [
                DEFAULT_BATCH_SIZE,
                int(validation_cases[0][1].shape[1]),
            ],
            "output_names": expected_output_names,
            "output_shapes": output_shapes or [],
            "validation_case_count": len(validation_cases),
            "validation_cases": [
                name for name, _ in validation_cases
            ],
            "max_absolute_error": max_absolute_errors,
            "runtime": "onnxruntime-cpu",
        }

    except ExportError:
        raise

    except Exception as error:
        raise ExportIntegrityError(
            f"The ONNX validation step failed: {error}"
        ) from error


# ============================================================================
# PUBLIC EXPORT API
# ============================================================================

def export_model(
    market: str,
    model_filename: str,
    *,
    identity: Any,
    output_root: Optional[Path | str] = None,
    configuration: Optional[Mapping[str, Any]] = None,
    opset_version: int = DEFAULT_ONNX_OPSET,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Export one selected .pth model with ONNX, JSON settings, and a manual.

    The ONNX file contains the technical feature order and model metadata.
    configurations.json contains only user-editable trading settings.
    manual.txt explains every setting, its unit, accepted values, and examples.
    """
    normalized_filename = _validate_model_filename(model_filename)
    normalized_market = str(market or "").strip().upper()
    if not normalized_market:
        raise ExportValidationError("market must be a non-empty symbol.")
    if identity is None:
        raise ExportValidationError("A complete TradingBot identity is required for model export.")
    if isinstance(opset_version, bool) or int(opset_version) != opset_version or int(opset_version) < 13:
        raise ExportValidationError("opset_version must be an integer of at least 13.")
    selected_opset = int(opset_version)

    if progress_callback is not None and not callable(progress_callback):
        raise ExportValidationError(
            "progress_callback must be callable."
        )

    _report_export_progress(
        progress_callback,
        0,
        "Starting export",
    )

    onnx_module, onnxruntime_module = _require_onnx_dependencies()

    try:
        _report_export_progress(
            progress_callback,
            5,
            "Loading model",
        )

        model, scaler, checkpoint = memory_engine.load_model(
            normalized_market,
            identity=identity,
            model_filename=normalized_filename,
            require_approved=False,
        )
        
    except Exception as error:
        raise ExportError(f"The selected model could not be loaded: {error}") from error

    if not isinstance(checkpoint, Mapping):
        raise ExportIntegrityError("The selected model did not return valid checkpoint metadata.")
    if model is None or scaler is None:
        raise ExportIntegrityError("The selected checkpoint does not contain both a model and a fitted scaler.")

    _report_export_progress(
        progress_callback,
        10,
        "Model loaded",
    )

    input_size, feature_names, feature_schema_hash = _validate_model_contract(
        model,
        scaler,
        checkpoint,
    )
    model.eval()
    wrapper = _OnnxInferenceModule(model, scaler).eval()

    _report_export_progress(
        progress_callback,
        15,
        "Model contract validated",
    )

    export_root = _resolve_artifact_root(output_root)
    artifact_directory = export_root / _artifact_name(normalized_filename)
    artifact_directory.mkdir(parents=True, exist_ok=True)
    final_onnx_path = artifact_directory / f"{Path(normalized_filename).stem}.onnx"
    final_configuration_path = artifact_directory / DEFAULT_CONFIGURATION_FILENAME
    final_manual_path = artifact_directory / DEFAULT_MANUAL_FILENAME

    validation_cases = _build_validation_inputs(
        scaler,
        input_size,
    )

    sample_input = validation_cases[0][1]
    model_metadata = _build_model_metadata(
        market=normalized_market,
        model_filename=normalized_filename,
        checkpoint=checkpoint,
        input_size=input_size,
        feature_names=feature_names,
        feature_schema_hash=feature_schema_hash,
    )
    export_configuration = build_default_configuration(
        configuration=configuration,
    )

    temporary_onnx_path: Optional[Path] = None
    temporary_configuration_path: Optional[Path] = None
    temporary_manual_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".export_",
            suffix=".onnx",
            dir=artifact_directory,
            delete=False,
        ) as temporary_file:
            temporary_onnx_path = Path(temporary_file.name)

        _report_export_progress(
            progress_callback,
            20,
            "ONNX graph export started",
        )
        onnx_program = torch.onnx.export(
            wrapper,
            (sample_input,),
            input_names=["features"],
            output_names=[
                "action_probabilities",
                "price_parameters",
                "tp_before_sl_probability",
            ],
            opset_version=selected_opset,
            dynamo=True,
            verify=False,
        )
        save_onnx = getattr(onnx_program, "save", None)
        if not callable(save_onnx):
            raise ExportIntegrityError("The installed PyTorch ONNX exporter did not return a saveable ONNX program.")
        save_onnx(str(temporary_onnx_path), external_data=False)

        _report_export_progress(
            progress_callback,
            45,
            "ONNX graph exported",
        )

        if not temporary_onnx_path.is_file() or temporary_onnx_path.stat().st_size <= 0:
            raise ExportIntegrityError("The ONNX exporter did not create a valid model file.")

        _embed_onnx_metadata(
            temporary_onnx_path,
            onnx_module,
            model_metadata,
        )

        _report_export_progress(
            progress_callback,
            50,
            "ONNX metadata embedded",
        )

        _report_export_progress(
            progress_callback,
            55,
            "ONNX validation started",
        )

        validation = _validate_onnx_export(
            temporary_onnx_path,
            onnx_module,
            onnxruntime_module,
            wrapper,
            validation_cases,
            selected_opset,
            progress_callback=progress_callback,
        )

        _report_export_progress(
            progress_callback,
            88,
            "ONNX validation completed",
        )

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=".config_",
            suffix=".json",
            dir=artifact_directory,
            delete=False,
        ) as temporary_file:
            temporary_configuration_path = Path(temporary_file.name)
        _write_json_file(temporary_configuration_path, export_configuration)

        _report_export_progress(
            progress_callback,
            91,
            "Configuration created",
        )

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=".manual_",
            suffix=".txt",
            dir=artifact_directory,
            delete=False,
        ) as temporary_file:
            temporary_manual_path = Path(temporary_file.name)
        _write_manual_file(temporary_manual_path)

        _report_export_progress(
            progress_callback,
            95,
            "Manual created",
        )

        os.replace(temporary_onnx_path, final_onnx_path)
        temporary_onnx_path = None
        os.replace(temporary_configuration_path, final_configuration_path)
        temporary_configuration_path = None
        os.replace(temporary_manual_path, final_manual_path)
        temporary_manual_path = None

        _report_export_progress(
            progress_callback,
            99,
            "Export artifacts finalized",
        )

    except ExportError:
        raise
    except Exception as error:
        raise ExportError(f"The selected model could not be exported to ONNX: {error}") from error
    finally:
        if temporary_onnx_path is not None:
            temporary_onnx_path.unlink(missing_ok=True)
        if temporary_configuration_path is not None:
            temporary_configuration_path.unlink(missing_ok=True)
        if temporary_manual_path is not None:
            temporary_manual_path.unlink(missing_ok=True)

    return {
        "success": True,
        "market": normalized_market,
        "model_filename": normalized_filename,
        "model_version_id": checkpoint.get("model_version_id"),
        "onnx_path": str(final_onnx_path),
        "configuration_path": str(final_configuration_path),
        "manual_path": str(final_manual_path),
        "output_directory": str(artifact_directory),
        "feature_count": input_size,
        "feature_schema_hash": feature_schema_hash,
        "opset_version": validation["opset_version"],
        "validation": validation,
    }


__all__ = [
    "DEFAULT_CONFIGURATION",
    "DEFAULT_ONNX_OPSET",
    "DEFAULT_MANUAL_FILENAME",
    "CONFIGURATION_COMMENTS",
    "ExportDependencyError",
    "ExportError",
    "ExportIntegrityError",
    "ExportValidationError",
    "build_default_configuration",
    "export_model",
]
