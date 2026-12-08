"""Independent evaluation and approval gates for autonomous Spectline models."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import hashlib
import json
import math
import os
import re
import tempfile
import uuid

from dataclasses import asdict, dataclass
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
    from . import memory as memory_engine
    from . import scaling as scaling_engine

except ImportError:

    try:
        from engine import dataset as dataset_engine
        from engine import memory as memory_engine
        from engine import scaling as scaling_engine

    except ImportError:

        dataset_engine = None
        memory_engine = None
        scaling_engine = None


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

MODULE_SCHEMA_VERSION = 2
MODEL_TARGET_SCHEMA = "AUTONOMOUS_ACTION_ENTRY_SL_TP_V1"
DATASET_TARGET_NAME = MODEL_TARGET_SCHEMA
LEGACY_MODEL_TARGET_SCHEMA = "TP_BEFORE_SL_BINARY"
LEGACY_DATASET_TARGET_NAME = "TP_BEFORE_SL"
ACTION_CLASSES = ("WAIT", "BUY", "SELL")
ACTION_TO_INDEX = {name: index for index, name in enumerate(ACTION_CLASSES)}
INDEX_TO_ACTION = {index: name for name, index in ACTION_TO_INDEX.items()}
PRICE_TARGET_FIELDS = ("entry", "stop_loss", "take_profit")
PRICE_TARGET_UNITS = "ATR_OFFSETS_FROM_LAST_CLOSED_CLOSE"
EVALUATION_ARTIFACT_TYPE = "evaluation"
DEFAULT_CLASSIFICATION_THRESHOLD = 0.50
DEFAULT_CALIBRATION_BINS = 10
DEFAULT_BOOTSTRAP_SAMPLES = 0
EVALUATION_STORAGE_DIRECTORY = "EVALUATIONS"
EVALUATION_RECORD_TYPE = "MODEL_EVALUATION"


# ============================================================================
# ERRORS AND DATA TYPES
# ============================================================================

class EvaluationError(RuntimeError):
    """Base exception for model evaluation failures."""


class EvaluationValidationError(EvaluationError, ValueError):
    """Raised when evaluation inputs violate the evaluation contract."""


class EvaluationDependencyError(EvaluationError, ImportError):
    """Raised when a required evaluation dependency is unavailable."""


class EvaluationSchemaError(EvaluationError):
    """Raised when a model, scaler or dataset schema is incompatible."""


@dataclass(frozen=True)
class EvaluationPolicy:
    """Configurable quality gates for legacy and autonomous model evaluation."""

    # Legacy binary evaluation settings.
    minimum_samples: int = 50
    minimum_samples_per_class: int = 10
    minimum_roc_auc: float = 0.55
    minimum_balanced_accuracy: float = 0.50
    maximum_log_loss: float = 0.70
    maximum_brier_score: float = 0.24
    maximum_expected_calibration_error: float = 0.10
    maximum_calibration_gap: float = 0.20
    minimum_calibration_samples: int = 30
    require_both_classes: bool = True

    # Autonomous action and price prediction settings.
    minimum_samples_per_action: int = 10
    minimum_action_accuracy: float = 0.40
    minimum_action_macro_f1: float = 0.30
    maximum_action_log_loss: float = 1.20
    maximum_price_mae_atr: float = 1.50
    maximum_outcome_log_loss: float = 0.70

    # Approval requires an independently simulated trade result by default.
    require_trade_backtest: bool = True
    minimum_trade_count: int = 20
    minimum_profit_factor: float = 1.00
    minimum_expectancy_r: float = 0.0
    maximum_drawdown_r: float = 10.0

    def __post_init__(self) -> None:
        integer_fields = (
            "minimum_samples",
            "minimum_samples_per_class",
            "minimum_calibration_samples",
            "minimum_samples_per_action",
            "minimum_trade_count",
        )
        for field_name in integer_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool) or int(value) < 1:
                raise EvaluationValidationError(f"{field_name} must be a positive integer.")

        bounded_fields = (
            ("minimum_roc_auc", self.minimum_roc_auc, 0.0, 1.0),
            ("minimum_balanced_accuracy", self.minimum_balanced_accuracy, 0.0, 1.0),
            ("maximum_log_loss", self.maximum_log_loss, 0.0, None),
            ("maximum_brier_score", self.maximum_brier_score, 0.0, 1.0),
            ("maximum_expected_calibration_error", self.maximum_expected_calibration_error, 0.0, 1.0),
            ("maximum_calibration_gap", self.maximum_calibration_gap, 0.0, 1.0),
            ("minimum_action_accuracy", self.minimum_action_accuracy, 0.0, 1.0),
            ("minimum_action_macro_f1", self.minimum_action_macro_f1, 0.0, 1.0),
            ("maximum_action_log_loss", self.maximum_action_log_loss, 0.0, None),
            ("maximum_price_mae_atr", self.maximum_price_mae_atr, 0.0, None),
            ("maximum_outcome_log_loss", self.maximum_outcome_log_loss, 0.0, None),
            ("minimum_profit_factor", self.minimum_profit_factor, 0.0, None),
            ("minimum_expectancy_r", self.minimum_expectancy_r, -1_000_000.0, 1_000_000.0),
            ("maximum_drawdown_r", self.maximum_drawdown_r, 0.0, None),
        )
        for field_name, raw_value, minimum, maximum in bounded_fields:
            value = _finite_float(raw_value, field_name)
            if value < minimum or (maximum is not None and value > maximum):
                raise EvaluationValidationError(f"{field_name} is outside its permitted range.")

        if not isinstance(self.require_both_classes, bool):
            raise EvaluationValidationError("require_both_classes must be a boolean.")
        if not isinstance(self.require_trade_backtest, bool):
            raise EvaluationValidationError("require_trade_backtest must be a boolean.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================================
# VALIDATION HELPERS
# ============================================================================

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generated_id(prefix: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{timestamp}_{uuid.uuid4().hex[:10]}"

# ============================================================================
# RUNTIME EVALUATION STORAGE
# ============================================================================

def _safe_evaluation_id(value: Any) -> str:
    """Validate an evaluation identifier before using it in a path."""

    selected = str(value).strip()

    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}", selected)
        or selected in {".", ".."}
    ):
        raise EvaluationValidationError(
            "Invalid evaluation identifier."
        )

    return selected


def _evaluation_directory(identity: Any) -> Path:
    """
    Resolve the exact customer/market RUNTIME evaluation directory.
    """

    if memory_engine is None:
        raise EvaluationDependencyError(
            "engine.memory is unavailable."
        )

    runtime_resolver = getattr(
        memory_engine,
        "get_runtime_dir",
        None,
    )

    if not callable(runtime_resolver):
        raise EvaluationDependencyError(
            "The central RUNTIME path resolver is unavailable."
        )

    runtime_root = Path(
        runtime_resolver(identity)
    ).expanduser().resolve()

    return runtime_root / EVALUATION_STORAGE_DIRECTORY


def _evaluation_record_path(
    identity: Any,
    evaluation_id: str,
) -> Path:

    safe_id = _safe_evaluation_id(evaluation_id)

    return (
        _evaluation_directory(identity)
        / f"{safe_id}.json"
    )


def _evaluation_json_safe(value: Any) -> Any:
    """
    Convert evaluation data into deterministic JSON-compatible values.
    """

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return _evaluation_json_safe(value.item())

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, Mapping):
        return {
            str(key): _evaluation_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _evaluation_json_safe(item)
            for item in value
        ]

    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvaluationValidationError(
                "Evaluation report contains a non-finite number."
            )

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    raise EvaluationValidationError(
        f"Unsupported evaluation report value: {type(value).__name__}"
    )


def _canonical_evaluation_json(value: Any) -> bytes:
    return json.dumps(
        _evaluation_json_safe(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _persist_evaluation_report(
    report: Mapping[str, Any],
    *,
    identity: Any,
) -> Dict[str, Any]:
    """
    Persist one immutable evaluation report inside RUNTIME.

    The report is stored with its TradingBot identity and SHA-256 digest.
    """

    if not isinstance(report, Mapping):
        raise EvaluationValidationError(
            "Evaluation report must be a mapping."
        )

    evaluation_id = _safe_evaluation_id(
        report.get("evaluation_id")
    )

    identity_data = _identity_dict(identity)

    report_payload = _evaluation_json_safe(
        dict(report)
    )

    report_bytes = _canonical_evaluation_json(
        report_payload
    )

    report_hash = hashlib.sha256(
        report_bytes
    ).hexdigest()

    record = {
        "schema_version": MODULE_SCHEMA_VERSION,
        "record_type": EVALUATION_RECORD_TYPE,
        "evaluation_id": evaluation_id,
        "identity": identity_data,
        "created_at": _utc_now(),
        "model_version_id": str(
            report.get("model_version_id") or ""
        ),
        "payload_sha256": report_hash,
        "report": report_payload,
    }

    encoded_record = _canonical_evaluation_json(
        record
    )

    path = _evaluation_record_path(
        identity,
        evaluation_id,
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if path.exists():
        raise EvaluationValidationError(
            f"Evaluation record already exists: {evaluation_id}"
        )

    temporary_path: Optional[Path] = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{evaluation_id}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

            temporary_file.write(encoded_record)
            temporary_file.flush()

            os.fsync(temporary_file.fileno())

        if path.exists():
            raise EvaluationValidationError(
                f"Evaluation record already exists: {evaluation_id}"
            )

        os.replace(
            temporary_path,
            path,
        )

        temporary_path = None

    finally:

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return {
        "evaluation_id": evaluation_id,
        "storage": "RUNTIME",
        "path": str(path),
        "sha256": report_hash,
        "verified": True,
    }


def _load_evaluation_report(
    evaluation_id: str,
    *,
    identity: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Load and verify one persisted RUNTIME evaluation report.
    """

    safe_id = _safe_evaluation_id(evaluation_id)

    path = _evaluation_record_path(
        identity,
        safe_id,
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Evaluation report {safe_id!r} does not exist in RUNTIME."
        )

    try:

        record = json.loads(
            path.read_text(encoding="utf-8")
        )

    except (OSError, json.JSONDecodeError) as error:

        raise EvaluationSchemaError(
            "Persisted evaluation report is unreadable."
        ) from error

    if not isinstance(record, Mapping):
        raise EvaluationSchemaError(
            "Persisted evaluation record is malformed."
        )

    if record.get("schema_version") not in {1, MODULE_SCHEMA_VERSION}:
        raise EvaluationSchemaError(
            "Unsupported evaluation record schema."
        )

    if record.get("record_type") != EVALUATION_RECORD_TYPE:
        raise EvaluationSchemaError(
            "Invalid evaluation record type."
        )

    if str(record.get("evaluation_id")) != safe_id:
        raise EvaluationSchemaError(
            "Evaluation identifier does not match its filename."
        )

    expected_identity = _identity_dict(identity)

    if record.get("identity") != expected_identity:
        raise PermissionError(
            "Evaluation report belongs to a different TradingBot."
        )

    report = record.get("report")

    if not isinstance(report, Mapping):
        raise EvaluationSchemaError(
            "Persisted evaluation payload is malformed."
        )

    actual_hash = hashlib.sha256(
        _canonical_evaluation_json(report)
    ).hexdigest()

    expected_hash = str(
        record.get("payload_sha256") or ""
    )

    if not expected_hash or actual_hash != expected_hash:
        raise EvaluationSchemaError(
            "Evaluation report failed its SHA-256 integrity check."
        )

    if str(record.get("model_version_id")) != str(
        report.get("model_version_id")
    ):
        raise EvaluationSchemaError(
            "Evaluation record references an inconsistent model version."
        )

    artifact_info = {
        "evaluation_id": safe_id,
        "storage": "RUNTIME",
        "path": str(path),
        "sha256": actual_hash,
        "verified": True,
    }

    return dict(report), artifact_info


def _sha256_file(path: Any) -> str:
    """Calculate the SHA-256 digest of an existing model file."""

    selected_path = Path(path).expanduser().resolve()

    if not selected_path.is_file():
        raise EvaluationSchemaError(
            "The evaluated model checkpoint is unavailable."
        )

    digest = hashlib.sha256()

    try:

        with selected_path.open("rb") as file_handle:

            for chunk in iter(
                lambda: file_handle.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

    except OSError as error:

        raise EvaluationSchemaError(
            "The model checkpoint could not be verified."
        ) from error

    return digest.hexdigest()


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise EvaluationValidationError(f"{name} must be a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise EvaluationValidationError(f"{name} must be a finite number.") from error
    if not math.isfinite(result):
        raise EvaluationValidationError(f"{name} must be a finite number.")
    return result


def _identity_dict(identity: Any) -> Dict[str, str]:
    if identity is None:
        raise EvaluationValidationError("A complete TradingBot identity is required.")
    if isinstance(identity, Mapping):
        raw = dict(identity)
    else:
        method = getattr(identity, "as_dict", None)
        if not callable(method):
            raise EvaluationValidationError("identity must be a mapping or provide as_dict().")
        raw = dict(method())
    required = ("user_id", "market", "strategy_id", "tradingbot_id")
    missing = [key for key in required if raw.get(key) is None or not str(raw[key]).strip()]
    if missing:
        raise EvaluationValidationError("Identity is incomplete: " + ", ".join(missing))
    normalized = {key: str(raw[key]).strip() for key in required}
    normalized["market"] = normalized["market"].upper().replace("/", "_").replace("\\", "_")
    return normalized


def _normalise_split_name(value: Any) -> str:
    selected = str(value).strip().lower()
    if selected not in {"validation", "test"}:
        raise EvaluationValidationError("split must be 'validation' or 'test'.")
    return selected


def _dataset_arrays(dataset: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...], Dict[str, np.ndarray]]:
    if dataset_engine is None:
        raise EvaluationDependencyError("engine.dataset is unavailable.")
    legacy_validator = getattr(dataset_engine, "_validate_legacy_training_dataset", None)
    if not callable(legacy_validator):
        legacy_validator = getattr(dataset_engine, "validate_training_dataset", None)
    if not callable(legacy_validator):
        raise EvaluationDependencyError("The legacy dataset validator is unavailable.")
    validation = legacy_validator(dataset)
    if not isinstance(validation, Mapping) or validation.get("valid") is not True:
        errors = validation.get("errors", []) if isinstance(validation, Mapping) else []
        raise EvaluationValidationError("Dataset validation failed: " + "; ".join(str(item) for item in errors))

    try:
        features = np.asarray(dataset.get("features"), dtype=np.float32)
        targets = np.asarray(dataset.get("targets", dataset.get("labels")), dtype=np.int64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as error:
        raise EvaluationValidationError("Dataset features and targets must be numeric.") from error
    if features.ndim != 2 or features.shape[0] != targets.size:
        raise EvaluationValidationError("Dataset feature and target dimensions do not align.")
    if not np.all(np.isfinite(features)):
        raise EvaluationValidationError("Dataset feature matrix contains NaN or infinity.")
    if targets.size == 0 or not np.all(np.isin(targets, (0, 1))):
        raise EvaluationValidationError("Dataset targets must contain at least one binary 0/1 row.")

    names = tuple(str(item) for item in dataset.get("feature_names", ()))
    if len(names) != features.shape[1] or any(not item for item in names):
        raise EvaluationSchemaError("feature_names do not match the feature matrix width.")
    if len(set(names)) != len(names):
        raise EvaluationSchemaError("feature_names contain duplicate entries.")

    raw_splits = dataset.get("splits")
    if not isinstance(raw_splits, Mapping):
        raise EvaluationValidationError("Dataset has no chronological split metadata.")
    splits: Dict[str, np.ndarray] = {}
    for name in ("train", "validation", "test"):
        raw_indices = raw_splits.get(f"{name}_indices", [])
        if not isinstance(raw_indices, Sequence) or isinstance(raw_indices, (str, bytes)):
            raise EvaluationValidationError(f"splits.{name}_indices must be a sequence.")
        try:
            indices = np.asarray([int(item) for item in raw_indices], dtype=np.int64)
        except (TypeError, ValueError, OverflowError) as error:
            raise EvaluationValidationError(f"splits.{name}_indices contains invalid values.") from error
        if indices.size and (np.any(indices < 0) or np.any(indices >= targets.size)):
            raise EvaluationValidationError(f"splits.{name}_indices contains out-of-range indices.")
        splits[name] = indices

    combined = np.concatenate([splits[name] for name in ("train", "validation", "test")])
    if combined.size != np.unique(combined).size:
        raise EvaluationValidationError("Chronological dataset splits overlap.")

    sample_metadata = dataset.get("sample_metadata", [])
    label_metadata = dataset.get("label_metadata", [])
    if len(sample_metadata) != targets.size or len(label_metadata) != targets.size:
        raise EvaluationValidationError("Sample and label metadata must align with targets.")

    def _timestamp(record: Mapping[str, Any], name: str, row: int) -> int:
        try:
            value = int(record[name])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise EvaluationValidationError(f"Metadata row {row} is missing a valid {name}.") from error
        if value < 0:
            raise EvaluationValidationError(f"Metadata row {row} has a negative {name}.")
        return value

    decisions = np.asarray(
        [_timestamp(sample_metadata[index], "decision_time", index) for index in range(targets.size)],
        dtype=np.int64,
    )
    known_times = np.asarray(
        [_timestamp(label_metadata[index], "outcome_known_at", index) for index in range(targets.size)],
        dtype=np.int64,
    )
    exits = np.asarray(
        [_timestamp(label_metadata[index], "exit_time", index) for index in range(targets.size)],
        dtype=np.int64,
    )
    entries = np.asarray(
        [_timestamp(label_metadata[index], "entry_time", index) for index in range(targets.size)],
        dtype=np.int64,
    )

    if np.any(decisions > entries) or np.any(exits < entries) or np.any(known_times < exits):
        raise EvaluationValidationError("Dataset contains a label that violates trade chronology.")

    train_indices = splits["train"]
    validation_indices = splits["validation"]
    test_indices = splits["test"]
    if train_indices.size == 0:
        raise EvaluationValidationError("Dataset training split is empty.")
    if train_indices.size:
        if validation_indices.size:
            validation_start = int(np.min(decisions[validation_indices]))
            if int(np.max(decisions[train_indices])) >= validation_start:
                raise EvaluationValidationError("Train decisions are not before validation decisions.")
            if np.any(known_times[train_indices] >= validation_start):
                raise EvaluationValidationError("A training label became known after validation started.")
        if validation_indices.size and test_indices.size:
            test_start = int(np.min(decisions[test_indices]))
            if int(np.max(decisions[validation_indices])) >= test_start:
                raise EvaluationValidationError("Validation decisions are not before test decisions.")
            if np.any(known_times[validation_indices] >= test_start):
                raise EvaluationValidationError("A validation label became known after test started.")
        elif test_indices.size and not validation_indices.size:
            test_start = int(np.min(decisions[test_indices]))
            if int(np.max(decisions[train_indices])) >= test_start:
                raise EvaluationValidationError("Train decisions are not before test decisions.")
            if np.any(known_times[train_indices] >= test_start):
                raise EvaluationValidationError("A training label became known after test started.")

    return features, targets, names, splits


def _validate_identity_match(dataset: Mapping[str, Any], identity: Optional[Any]) -> Optional[Dict[str, str]]:
    if identity is None:
        return None
    expected = _identity_dict(identity)
    dataset_identity = dataset.get("identity")
    if dataset_identity is None:
        raise EvaluationValidationError("Dataset does not declare its TradingBot identity.")
    actual = _identity_dict(dataset_identity)
    if actual != expected:
        raise PermissionError("Dataset identity does not match the requested TradingBot.")
    return expected


def _scaler_is_train_only(scaler: Any) -> None:
    if scaling_engine is None:
        raise EvaluationDependencyError("engine.scaling is unavailable.")
    report = scaling_engine.validate_scaler(scaler)
    if not isinstance(report, Mapping) or report.get("valid") is not True:
        errors = report.get("errors", []) if isinstance(report, Mapping) else []
        raise EvaluationValidationError("Scaler validation failed: " + "; ".join(str(item) for item in errors))
    if str(getattr(scaler, "fit_scope", "")).upper() != "TRAIN_SPLIT_ONLY":
        raise EvaluationSchemaError("Evaluation requires a scaler fitted exclusively on the training split.")


def _extract_probabilities(model: Any, scaled_features: np.ndarray) -> np.ndarray:
    if torch is None:
        raise EvaluationDependencyError("PyTorch is required for model evaluation.")
    if not callable(model):
        raise EvaluationValidationError("model must be callable.")
    if scaled_features.ndim != 2:
        raise EvaluationValidationError("Scaled evaluation features must be a matrix.")
    if scaled_features.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)

    try:
        parameters = list(model.parameters())
        device = parameters[0].device if parameters else torch.device("cpu")
    except Exception:
        device = torch.device("cpu")

    was_training = bool(getattr(model, "training", False))
    if callable(getattr(model, "eval", None)):
        model.eval()
    try:
        with torch.no_grad():
            tensor = torch.as_tensor(scaled_features, dtype=torch.float32, device=device)
            outputs = model(tensor)
            if isinstance(outputs, Mapping):
                probability_tensor = outputs.get("tp_before_sl_probability")
                if probability_tensor is None and outputs.get("tp_before_sl_logit") is not None:
                    probability_tensor = torch.sigmoid(outputs["tp_before_sl_logit"])
            elif isinstance(outputs, torch.Tensor):
                probability_tensor = torch.sigmoid(outputs) if outputs.ndim == 2 and outputs.shape[1] == 1 else outputs
            else:
                probability_tensor = None
            if not isinstance(probability_tensor, torch.Tensor):
                raise EvaluationSchemaError("Model output does not expose TP-before-SL probabilities.")
            probabilities = probability_tensor.detach().to("cpu").numpy().reshape(-1).astype(np.float64)
    finally:
        if was_training and callable(getattr(model, "train", None)):
            model.train()

    if probabilities.size != scaled_features.shape[0]:
        raise EvaluationSchemaError("Model probability count does not match the evaluation sample count.")
    if not np.all(np.isfinite(probabilities)):
        raise EvaluationValidationError("Model returned non-finite probabilities.")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise EvaluationValidationError("Model probabilities must be within [0, 1].")
    return probabilities


# ============================================================================
# METRIC CALCULATIONS
# ============================================================================

def _roc_auc(targets: np.ndarray, probabilities: np.ndarray) -> Optional[float]:
    positives = int(np.sum(targets == 1))
    negatives = int(np.sum(targets == 0))
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    ranks = np.empty(targets.size, dtype=np.float64)
    position = 0
    while position < targets.size:
        end = position + 1
        while end < targets.size and sorted_probabilities[end] == sorted_probabilities[position]:
            end += 1
        average_rank = ((position + 1) + end) / 2.0
        ranks[order[position:end]] = average_rank
        position = end
    positive_rank_sum = float(np.sum(ranks[targets == 1]))
    return float((positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def _average_precision(targets: np.ndarray, probabilities: np.ndarray) -> Optional[float]:
    positives = int(np.sum(targets == 1))
    if positives == 0:
        return None
    order = np.argsort(-probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    sorted_targets = targets[order]
    cumulative_true_positives = 0
    cumulative_false_positives = 0
    previous_recall = 0.0
    average_precision = 0.0
    position = 0
    while position < targets.size:
        end = position + 1
        while end < targets.size and sorted_probabilities[end] == sorted_probabilities[position]:
            end += 1
        group_targets = sorted_targets[position:end]
        cumulative_true_positives += int(np.sum(group_targets == 1))
        cumulative_false_positives += int(np.sum(group_targets == 0))
        recall = cumulative_true_positives / positives
        precision = cumulative_true_positives / max(1, cumulative_true_positives + cumulative_false_positives)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        position = end
    return float(average_precision)


def _wilson_interval(successes: int, total: int, z_score: float = 1.959963984540054) -> Optional[Dict[str, float]]:
    if total <= 0:
        return None
    proportion = successes / total
    z_squared = z_score * z_score
    denominator = 1.0 + z_squared / total
    center = (proportion + z_squared / (2.0 * total)) / denominator
    margin = (
        z_score
        * math.sqrt((proportion * (1.0 - proportion) / total) + z_squared / (4.0 * total * total))
        / denominator
    )
    return {"lower": max(0.0, center - margin), "upper": min(1.0, center + margin), "confidence_level": 0.95}


def _calibration_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    bin_count: int,
) -> Dict[str, Any]:
    edges = np.linspace(0.0, 1.0, int(bin_count) + 1)
    bins: List[Dict[str, Any]] = []
    total = int(targets.size)
    ece = 0.0
    maximum_gap = 0.0
    occupied = 0
    for index in range(int(bin_count)):
        lower = float(edges[index])
        upper = float(edges[index + 1])
        if index == int(bin_count) - 1:
            selected = (probabilities >= lower) & (probabilities <= upper)
        else:
            selected = (probabilities >= lower) & (probabilities < upper)
        count = int(np.sum(selected))
        if count:
            occupied += 1
            mean_probability = float(np.mean(probabilities[selected]))
            observed_rate = float(np.mean(targets[selected]))
            gap = abs(mean_probability - observed_rate)
            ece += (count / max(1, total)) * gap
            maximum_gap = max(maximum_gap, gap)
        else:
            mean_probability = None
            observed_rate = None
            gap = None
        bins.append(
            {
                "bin_index": index,
                "lower_bound": lower,
                "upper_bound": upper,
                "sample_count": count,
                "mean_predicted_probability": mean_probability,
                "observed_positive_rate": observed_rate,
                "absolute_calibration_gap": gap,
            }
        )
    return {
        "expected_calibration_error": float(ece),
        "maximum_calibration_error": float(maximum_gap),
        "occupied_bin_count": occupied,
        "bin_count": int(bin_count),
        "bins": bins,
        "assessment": "ASSESSED_NOT_CALIBRATED",
    }


def _calculate_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
    calibration_bins: int,
) -> Dict[str, Any]:
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if y.size != p.size:
        raise EvaluationValidationError("Target and probability lengths do not match.")
    if y.size == 0:
        raise EvaluationValidationError("The selected evaluation split is empty.")
    if not np.all(np.isin(y, (0, 1))):
        raise EvaluationValidationError("Evaluation targets must contain only 0 and 1.")
    if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise EvaluationValidationError("Probabilities must be finite and within [0, 1].")

    clipped = np.clip(p, 1e-7, 1.0 - 1e-7)
    predicted = (p >= threshold).astype(np.int64)
    true_positive = int(np.sum((y == 1) & (predicted == 1)))
    true_negative = int(np.sum((y == 0) & (predicted == 0)))
    false_positive = int(np.sum((y == 0) & (predicted == 1)))
    false_negative = int(np.sum((y == 1) & (predicted == 0)))
    count = int(y.size)
    positives = int(np.sum(y == 1))
    negatives = count - positives

    accuracy = (true_positive + true_negative) / count
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / positives if positives else None
    specificity = true_negative / negatives if negatives else None
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if recall is not None and precision + recall > 0.0
        else (0.0 if recall is not None else None)
    )
    recalls = []
    if positives:
        recalls.append(float(recall))
    if negatives:
        recalls.append(float(specificity))
    balanced_accuracy = float(np.mean(recalls)) if len(recalls) == 2 else None

    denominator = math.sqrt(
        (true_positive + false_positive)
        * (true_positive + false_negative)
        * (true_negative + false_positive)
        * (true_negative + false_negative)
    )
    matthews_correlation = (
        (true_positive * true_negative - false_positive * false_negative) / denominator
        if denominator > 0.0
        else None
    )
    log_loss = float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1.0 - clipped)))
    brier_score = float(np.mean((p - y) ** 2))
    calibration = _calibration_metrics(y, p, calibration_bins)

    return {
        "sample_count": count,
        "class_counts": {"SL_FIRST": negatives, "TP_FIRST": positives},
        "positive_rate": float(positives / count),
        "mean_predicted_probability": float(np.mean(p)),
        "classification_threshold": float(threshold),
        "confusion_matrix": {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
        "accuracy": float(accuracy),
        "accuracy_confidence_interval_95": _wilson_interval(true_positive + true_negative, count),
        "balanced_accuracy": balanced_accuracy,
        "precision": float(precision),
        "recall": None if recall is None else float(recall),
        "specificity": None if specificity is None else float(specificity),
        "f1_score": None if f1 is None else float(f1),
        "matthews_correlation_coefficient": None if matthews_correlation is None else float(matthews_correlation),
        "roc_auc": _roc_auc(y, p),
        "average_precision": _average_precision(y, p),
        "log_loss": log_loss,
        "brier_score": brier_score,
        "calibration": calibration,
    }


def _approval_gate(
    metrics: Mapping[str, Any],
    policy: EvaluationPolicy,
    *,
    split: str,
    versioned_model: bool = False,
) -> Dict[str, Any]:
    reasons: List[str] = []
    sample_count = int(metrics.get("sample_count", 0))
    class_counts = metrics.get("class_counts", {})
    negative_count = int(class_counts.get("SL_FIRST", 0))
    positive_count = int(class_counts.get("TP_FIRST", 0))
    calibration = metrics.get("calibration", {})

    if split != "test":
        reasons.append("APPROVAL_REQUIRES_HELD_OUT_TEST_SPLIT")
    if not versioned_model:
        reasons.append("VERSIONED_MODEL_EVALUATION_REQUIRED")
    if sample_count < policy.minimum_samples:
        reasons.append("INSUFFICIENT_TEST_SAMPLE_COUNT")
    if policy.require_both_classes and (negative_count == 0 or positive_count == 0):
        reasons.append("BOTH_OUTCOME_CLASSES_REQUIRED")
    if negative_count < policy.minimum_samples_per_class or positive_count < policy.minimum_samples_per_class:
        reasons.append("INSUFFICIENT_SAMPLES_PER_CLASS")

    roc_auc = metrics.get("roc_auc")
    if roc_auc is None or float(roc_auc) < policy.minimum_roc_auc:
        reasons.append("ROC_AUC_BELOW_MINIMUM")
    balanced_accuracy = metrics.get("balanced_accuracy")
    if balanced_accuracy is None or float(balanced_accuracy) < policy.minimum_balanced_accuracy:
        reasons.append("BALANCED_ACCURACY_BELOW_MINIMUM")

    log_loss = metrics.get("log_loss")
    if log_loss is None or float(log_loss) > policy.maximum_log_loss:
        reasons.append("LOG_LOSS_ABOVE_MAXIMUM")
    brier_score = metrics.get("brier_score")
    if brier_score is None or float(brier_score) > policy.maximum_brier_score:
        reasons.append("BRIER_SCORE_ABOVE_MAXIMUM")

    if sample_count < policy.minimum_calibration_samples:
        reasons.append("INSUFFICIENT_CALIBRATION_SAMPLE_COUNT")
    ece = calibration.get("expected_calibration_error") if isinstance(calibration, Mapping) else None
    mce = calibration.get("maximum_calibration_error") if isinstance(calibration, Mapping) else None
    if ece is None or float(ece) > policy.maximum_expected_calibration_error:
        reasons.append("EXPECTED_CALIBRATION_ERROR_ABOVE_MAXIMUM")
    if mce is None or float(mce) > policy.maximum_calibration_gap:
        reasons.append("MAXIMUM_CALIBRATION_GAP_ABOVE_MAXIMUM")

    return {
        "passed": not reasons,
        "approval_eligible": split == "test" and not reasons,
        "blocking_reasons": reasons,
        "policy": policy.to_dict(),
        "evaluated_split": split,
        "test_split_required": True,
        "versioned_model_required": True,
        "calibration_was_fitted": False,
    }


# ============================================================================
# AUTONOMOUS MULTI-OUTPUT EVALUATION
# ============================================================================

def _autonomous_dataset_arrays(
    dataset: Mapping[str, Any],
) -> Dict[str, Any]:
    """Validate and normalize the autonomous multi-output dataset."""
    if dataset_engine is None:
        raise EvaluationDependencyError("engine.dataset is unavailable.")
    validator = getattr(dataset_engine, "validate_training_dataset", None)
    if not callable(validator):
        raise EvaluationDependencyError("The autonomous dataset validator is unavailable.")
    validation = validator(dataset)
    if not isinstance(validation, Mapping) or validation.get("valid") is not True:
        errors = validation.get("errors", []) if isinstance(validation, Mapping) else []
        raise EvaluationValidationError(
            "Autonomous dataset validation failed: " + "; ".join(str(item) for item in errors)
        )

    try:
        features = np.asarray(dataset.get("features"), dtype=np.float32)
        actions = np.asarray(dataset.get("action_targets", dataset.get("targets")), dtype=np.int64).reshape(-1)
        price_targets = np.asarray(dataset.get("price_targets"), dtype=np.float32)
        raw_prices = np.asarray(dataset.get("price_targets_raw"), dtype=np.float64)
        price_masks = np.asarray(dataset.get("price_target_masks"), dtype=bool)
        outcomes = np.asarray(dataset.get("outcome_targets"), dtype=np.int64).reshape(-1)
        outcome_mask = np.asarray(dataset.get("outcome_mask"), dtype=bool).reshape(-1)
    except (TypeError, ValueError, OverflowError) as error:
        raise EvaluationValidationError("Autonomous dataset arrays must be numeric.") from error

    if features.ndim != 2 or features.shape[0] != actions.size or actions.size == 0:
        raise EvaluationValidationError("Autonomous features and action targets do not align.")
    sample_count = int(actions.size)
    if price_targets.shape != (sample_count, 3) or raw_prices.shape != (sample_count, 3):
        raise EvaluationValidationError("Autonomous price target arrays must have shape (samples, 3).")
    if price_masks.shape != (sample_count, 3):
        raise EvaluationValidationError("Autonomous price masks must have shape (samples, 3).")
    if outcomes.shape != (sample_count,) or outcome_mask.shape != (sample_count,):
        raise EvaluationValidationError("Autonomous outcome targets and masks do not align.")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(price_targets)) or not np.all(np.isfinite(raw_prices)):
        raise EvaluationValidationError("Autonomous dataset contains non-finite numeric values.")
    if not np.all(np.isin(actions, (0, 1, 2))):
        raise EvaluationValidationError("Autonomous action targets must use WAIT=0, BUY=1 or SELL=2.")

    feature_names = tuple(str(item) for item in dataset.get("feature_names", ()))
    if len(feature_names) != features.shape[1] or len(set(feature_names)) != len(feature_names):
        raise EvaluationSchemaError("Autonomous feature names do not match the feature matrix.")
    feature_schema = dataset.get("feature_schema", {})
    if not isinstance(feature_schema, Mapping):
        raise EvaluationSchemaError("Autonomous dataset has no valid feature schema.")
    schema_hash = str(
        feature_schema.get("sha256")
        or dataset.get("feature_schema_hash")
        or ""
    ).strip().lower()
    if not schema_hash:
        raise EvaluationSchemaError("Autonomous feature schema hash is missing.")
    expected_hash = hashlib.sha256("\n".join(feature_names).encode("utf-8")).hexdigest()
    if schema_hash != expected_hash:
        raise EvaluationSchemaError("Autonomous feature schema hash does not match the ordered feature names.")
    if int(feature_schema.get("feature_count", -1)) != features.shape[1]:
        raise EvaluationSchemaError("Autonomous feature schema feature_count does not match the matrix width.")
    declared_names = tuple(str(item) for item in feature_schema.get("feature_names", feature_names))
    if declared_names != feature_names:
        raise EvaluationSchemaError("Autonomous feature schema order does not match feature_names.")
    target_schema = dataset.get("target_schema", {})
    if isinstance(target_schema, Mapping):
        declared_actions = tuple(target_schema.get("action_classes", ACTION_CLASSES))
        if declared_actions != ACTION_CLASSES:
            raise EvaluationSchemaError("Autonomous target schema action order is incompatible.")
        declared_prices = tuple(target_schema.get("price_fields", PRICE_TARGET_FIELDS))
        if declared_prices != PRICE_TARGET_FIELDS:
            raise EvaluationSchemaError("Autonomous target schema price field order is incompatible.")
        declared_units = str(target_schema.get("price_units", PRICE_TARGET_UNITS))
        if declared_units != PRICE_TARGET_UNITS:
            raise EvaluationSchemaError("Autonomous target schema price units are incompatible.")

    raw_splits = dataset.get("splits")
    if not isinstance(raw_splits, Mapping):
        raise EvaluationValidationError("Autonomous dataset has no chronological split metadata.")
    splits: Dict[str, np.ndarray] = {}
    for name in ("train", "validation", "test"):
        raw = raw_splits.get(f"{name}_indices", [])
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise EvaluationValidationError(f"splits.{name}_indices must be a sequence.")
        try:
            values = np.asarray([int(item) for item in raw], dtype=np.int64)
        except (TypeError, ValueError, OverflowError) as error:
            raise EvaluationValidationError(f"splits.{name}_indices contains invalid values.") from error
        if values.size and (np.any(values < 0) or np.any(values >= sample_count)):
            raise EvaluationValidationError(f"splits.{name}_indices contains out-of-range values.")
        if values.size:
            times = [int(dataset["sample_metadata"][int(index)]["decision_time"]) for index in values]
            if times != sorted(times):
                raise EvaluationValidationError(f"The {name} split is not chronological.")
        splits[name] = values

    combined = np.concatenate([splits[name] for name in ("train", "validation", "test")])
    if combined.size != np.unique(combined).size:
        raise EvaluationValidationError("Autonomous chronological splits overlap.")
    if splits["train"].size == 0:
        raise EvaluationValidationError("Autonomous training split is empty.")

    sample_metadata = dataset.get("sample_metadata", [])
    label_metadata = dataset.get("label_metadata", [])
    if not isinstance(sample_metadata, Sequence) or isinstance(sample_metadata, (str, bytes)) or len(sample_metadata) != sample_count:
        raise EvaluationValidationError("sample_metadata must align with autonomous target rows.")
    if not isinstance(label_metadata, Sequence) or isinstance(label_metadata, (str, bytes)) or len(label_metadata) != sample_count:
        raise EvaluationValidationError("label_metadata must align with autonomous target rows.")

    decision_times = np.empty(sample_count, dtype=np.int64)
    available_times = np.empty(sample_count, dtype=np.int64)
    for index, (sample, label) in enumerate(zip(sample_metadata, label_metadata)):
        if not isinstance(sample, Mapping) or not isinstance(label, Mapping):
            raise EvaluationValidationError(f"Autonomous metadata row {index} must be a mapping.")
        try:
            decision = int(sample["decision_time"])
            cutoff = int(sample["feature_cutoff_time"])
            label_decision = int(label["decision_time"])
            available = int(sample["label_available_at"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise EvaluationValidationError(f"Autonomous metadata row {index} has invalid time fields.") from error
        if decision != cutoff or decision != label_decision or available < decision:
            raise EvaluationValidationError(f"Autonomous metadata row {index} violates point-in-time chronology.")
        close_map = sample.get("latest_closed_candle_close_time_by_timeframe", {})
        if isinstance(close_map, Mapping):
            for timeframe, close_time in close_map.items():
                if close_time is not None and int(close_time) > decision:
                    raise EvaluationSchemaError(
                        f"Future {timeframe} feature data is present at decision time {decision}."
                    )
        decision_times[index] = decision
        available_times[index] = available

    validation_indices = splits["validation"]
    test_indices = splits["test"]
    if validation_indices.size:
        boundary = int(np.min(decision_times[validation_indices]))
        if int(np.max(decision_times[splits["train"]])) >= boundary:
            raise EvaluationValidationError("Train decisions overlap the validation period.")
        if np.any(available_times[splits["train"]] >= boundary):
            raise EvaluationValidationError("Training labels were not purged before validation began.")
    if validation_indices.size and test_indices.size:
        boundary = int(np.min(decision_times[test_indices]))
        if int(np.max(decision_times[validation_indices])) >= boundary:
            raise EvaluationValidationError("Validation decisions overlap the test period.")
        if np.any(available_times[validation_indices] >= boundary):
            raise EvaluationValidationError("Validation labels were not purged before test began.")
    elif test_indices.size:
        boundary = int(np.min(decision_times[test_indices]))
        if int(np.max(decision_times[splits["train"]])) >= boundary:
            raise EvaluationValidationError("Train decisions overlap the test period.")
        if np.any(available_times[splits["train"]] >= boundary):
            raise EvaluationValidationError("Training labels were not purged before test began.")

    return {
        "features": features,
        "actions": actions,
        "price_targets": price_targets,
        "raw_prices": raw_prices,
        "price_masks": price_masks,
        "outcomes": outcomes,
        "outcome_mask": outcome_mask,
        "feature_names": feature_names,
        "feature_schema_hash": schema_hash,
        "feature_schema": feature_schema,
        "splits": splits,
        "sample_metadata": sample_metadata,
        "label_metadata": label_metadata,
        "decision_times": decision_times,
        "available_times": available_times,
        "validation": dict(validation),
    }


def _run_autonomous_model(model: Any, scaled_features: np.ndarray) -> Dict[str, np.ndarray]:
    """Run the three-head model without changing its prior training state."""
    if torch is None:
        raise EvaluationDependencyError("PyTorch is required for autonomous evaluation.")
    if not callable(model):
        raise EvaluationValidationError("model must be callable.")
    matrix = np.asarray(scaled_features, dtype=np.float32)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise EvaluationValidationError("Scaled autonomous features must be a finite matrix.")
    if matrix.shape[0] == 0:
        raise EvaluationValidationError("The selected evaluation split is empty.")

    try:
        parameters = list(model.parameters())
        device = parameters[0].device if parameters else torch.device("cpu")
    except Exception:
        device = torch.device("cpu")
    was_training = bool(getattr(model, "training", False))
    if callable(getattr(model, "eval", None)):
        model.eval()
    try:
        with torch.no_grad():
            outputs = model(torch.as_tensor(matrix, dtype=torch.float32, device=device))
            if not isinstance(outputs, Mapping):
                raise EvaluationSchemaError("Autonomous model must return named output tensors.")
            action_probabilities = outputs.get("action_probabilities")
            if action_probabilities is None and isinstance(outputs.get("action_logits"), torch.Tensor):
                action_probabilities = torch.softmax(outputs["action_logits"], dim=1)
            price_parameters = outputs.get("price_parameters")
            outcome_probability = outputs.get("outcome_probability")
            if not isinstance(action_probabilities, torch.Tensor):
                raise EvaluationSchemaError("Model output is missing action_probabilities.")
            if not isinstance(price_parameters, torch.Tensor):
                raise EvaluationSchemaError("Model output is missing price_parameters.")
            if not isinstance(outcome_probability, torch.Tensor):
                raise EvaluationSchemaError("Model output is missing outcome_probability.")
            action_values = action_probabilities.detach().cpu().numpy().astype(np.float64)
            price_values = price_parameters.detach().cpu().numpy().astype(np.float64)
            outcome_values = outcome_probability.detach().cpu().numpy().reshape(-1).astype(np.float64)
    finally:
        if was_training and callable(getattr(model, "train", None)):
            model.train()

    row_count = matrix.shape[0]
    if action_values.shape != (row_count, 3):
        raise EvaluationSchemaError("Model action probability output must have shape (samples, 3).")
    if price_values.shape != (row_count, 3):
        raise EvaluationSchemaError("Model price parameter output must have shape (samples, 3).")
    if outcome_values.shape != (row_count,):
        raise EvaluationSchemaError("Model outcome probability output must have one value per sample.")
    if not np.all(np.isfinite(action_values)) or not np.all(np.isfinite(price_values)) or not np.all(np.isfinite(outcome_values)):
        raise EvaluationValidationError("Model returned non-finite autonomous outputs.")
    if np.any(action_values < 0.0) or np.any(action_values > 1.0):
        raise EvaluationValidationError("Action probabilities must be in [0, 1].")
    if not np.allclose(np.sum(action_values, axis=1), 1.0, atol=1e-4):
        raise EvaluationValidationError("Action probabilities must sum to one per sample.")
    if np.any(outcome_values < 0.0) or np.any(outcome_values > 1.0):
        raise EvaluationValidationError("Outcome probabilities must be in [0, 1].")
    if np.any(price_values[:, 1:] <= 0.0):
        raise EvaluationSchemaError("Predicted SL and TP distances must be strictly positive.")
    return {
        "action_probabilities": action_values,
        "price_parameters": price_values,
        "outcome_probabilities": outcome_values,
    }


def _multiclass_calibration(
    targets: np.ndarray,
    probabilities: np.ndarray,
    bin_count: int,
) -> Dict[str, Any]:
    confidence = np.max(probabilities, axis=1)
    predicted = np.argmax(probabilities, axis=1)
    correct = (predicted == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(bin_count) + 1)
    bins: List[Dict[str, Any]] = []
    ece = 0.0
    maximum_gap = 0.0
    occupied = 0
    for index in range(int(bin_count)):
        lower, upper = float(edges[index]), float(edges[index + 1])
        selected = (confidence >= lower) & (
            (confidence <= upper) if index == int(bin_count) - 1 else (confidence < upper)
        )
        count = int(np.sum(selected))
        if count:
            occupied += 1
            mean_confidence = float(np.mean(confidence[selected]))
            accuracy = float(np.mean(correct[selected]))
            gap = abs(mean_confidence - accuracy)
            ece += count / max(1, targets.size) * gap
            maximum_gap = max(maximum_gap, gap)
        else:
            mean_confidence = accuracy = gap = None
        bins.append({
            "bin_index": index,
            "lower_bound": lower,
            "upper_bound": upper,
            "sample_count": count,
            "mean_confidence": mean_confidence,
            "observed_accuracy": accuracy,
            "absolute_calibration_gap": gap,
        })
    return {
        "expected_calibration_error": float(ece),
        "maximum_calibration_error": float(maximum_gap),
        "occupied_bin_count": occupied,
        "bin_count": int(bin_count),
        "bins": bins,
        "assessment": "ASSESSED_NOT_CALIBRATED",
    }


def _autonomous_action_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
    calibration_bins: int,
) -> Dict[str, Any]:
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != (y.size, 3) or y.size == 0:
        raise EvaluationValidationError("Action targets and probabilities do not align.")
    if not np.all(np.isin(y, (0, 1, 2))):
        raise EvaluationValidationError("Action targets must be WAIT=0, BUY=1 or SELL=2.")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise EvaluationValidationError("Action probabilities must be finite values in [0, 1].")
    if not np.allclose(np.sum(p, axis=1), 1.0, atol=1e-4):
        raise EvaluationValidationError("Action probabilities must sum to one per sample.")
    if not 0.0 < float(threshold) < 1.0:
        raise EvaluationValidationError("threshold must be strictly between 0 and 1.")
    predicted = np.argmax(p, axis=1).astype(np.int64)
    confidence = np.max(p, axis=1)
    predicted = np.where(confidence >= float(threshold), predicted, 0)

    confusion = np.zeros((3, 3), dtype=np.int64)
    for actual, forecast in zip(y, predicted):
        confusion[int(actual), int(forecast)] += 1
    per_class: Dict[str, Any] = {}
    f1_values: List[float] = []
    recalls: List[float] = []
    supports: List[int] = []
    for index, name in enumerate(ACTION_CLASSES):
        tp = int(confusion[index, index])
        fp = int(np.sum(confusion[:, index]) - tp)
        fn = int(np.sum(confusion[index, :]) - tp)
        support = int(np.sum(y == index))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else None
        f1 = (2.0 * precision * recall / (precision + recall)) if recall is not None and precision + recall else (0.0 if recall is not None else None)
        per_class[name] = {
            "support": support,
            "precision": float(precision),
            "recall": None if recall is None else float(recall),
            "f1_score": None if f1 is None else float(f1),
        }
        supports.append(support)
        if recall is not None:
            recalls.append(float(recall))
        if f1 is not None:
            f1_values.append(float(f1))

    clipped = np.clip(p, 1e-7, 1.0)
    row_indices = np.arange(y.size)
    log_loss = float(-np.mean(np.log(clipped[row_indices, y])))
    one_hot = np.eye(3, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))
    correct = predicted == y
    action_counts = {name: int(np.sum(y == index)) for index, name in enumerate(ACTION_CLASSES)}
    predicted_counts = {name: int(np.sum(predicted == index)) for index, name in enumerate(ACTION_CLASSES)}
    return {
        "sample_count": int(y.size),
        "class_counts": action_counts,
        "predicted_class_counts": predicted_counts,
        "confusion_matrix": {
            "labels": list(ACTION_CLASSES),
            "rows_actual_columns_predicted": confusion.tolist(),
        },
        "accuracy": float(np.mean(correct)),
        "balanced_accuracy": float(np.mean(recalls)) if len(recalls) == 3 else None,
        "macro_f1": float(np.mean(f1_values)) if len(f1_values) == 3 else None,
        "weighted_f1": float(
            sum(
                (0.0 if per_class[name]["f1_score"] is None else per_class[name]["f1_score"])
                * per_class[name]["support"]
                for name in ACTION_CLASSES
            ) / y.size
        ),
        "per_class": per_class,
        "multiclass_log_loss": log_loss,
        "multiclass_brier_score": brier,
        "mean_top_probability": float(np.mean(confidence)),
        "confidence_threshold": float(threshold),
        "action_coverage": float(np.mean(predicted != 0)),
        "wait_rate": float(np.mean(predicted == 0)),
        "calibration": _multiclass_calibration(y, p, int(calibration_bins)),
    }


def _price_parameter_targets(actions: np.ndarray, price_targets: np.ndarray) -> np.ndarray:
    """Convert ordered price offsets into entry and positive SL/TP distances."""
    values = np.asarray(price_targets, dtype=np.float64)
    result = np.zeros_like(values, dtype=np.float64)
    entry = values[:, 0]
    is_buy = np.asarray(actions) == 1
    is_sell = np.asarray(actions) == 2
    result[:, 0] = entry
    result[is_buy, 1] = entry[is_buy] - values[is_buy, 1]
    result[is_sell, 1] = values[is_sell, 1] - entry[is_sell]
    result[is_buy, 2] = values[is_buy, 2] - entry[is_buy]
    result[is_sell, 2] = entry[is_sell] - values[is_sell, 2]
    return result


def _regression_summary(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, Any]:
    if actual.size == 0:
        return {"sample_count": 0, "mae": None, "rmse": None, "median_absolute_error": None}
    errors = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    absolute = np.abs(errors)
    return {
        "sample_count": int(errors.size),
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "median_absolute_error": float(np.median(absolute)),
        "mean_error": float(np.mean(errors)),
    }


def _autonomous_price_metrics(
    actions: np.ndarray,
    price_targets: np.ndarray,
    price_masks: np.ndarray,
    predicted_parameters: np.ndarray,
    raw_price_targets: np.ndarray,
    sample_metadata: Sequence[Mapping[str, Any]],
    selected_indices: np.ndarray,
) -> Dict[str, Any]:
    actual_parameters = _price_parameter_targets(actions, price_targets)
    names = ("entry_offset_atr", "stop_loss_distance_atr", "take_profit_distance_atr")
    parameter_metrics: Dict[str, Any] = {}
    all_errors: List[np.ndarray] = []
    for column, name in enumerate(names):
        mask = price_masks[:, column].astype(bool)
        metric = _regression_summary(actual_parameters[mask, column], predicted_parameters[mask, column])
        parameter_metrics[name] = metric
        if mask.any():
            all_errors.append(np.abs(predicted_parameters[mask, column] - actual_parameters[mask, column]))
    combined_mae = float(np.mean(np.concatenate(all_errors))) if all_errors else None

    absolute_metrics: Dict[str, Any] = {}
    absolute_errors: Dict[str, List[float]] = {"entry": [], "stop_loss": [], "take_profit": []}
    for local_index, dataset_index in enumerate(selected_indices):
        action = int(actions[local_index])
        if action == 0:
            continue
        metadata = sample_metadata[int(dataset_index)]
        reference = _finite_float(metadata.get("current_price_at_decision"), "current_price_at_decision")
        atr = _finite_float(metadata.get("atr_at_decision"), "atr_at_decision")
        if reference is None or atr is None or reference <= 0.0 or atr <= 0.0:
            continue
        entry_offset, stop_distance, take_distance = [float(value) for value in predicted_parameters[local_index]]
        if action == 1:
            predicted_offsets = (entry_offset, entry_offset - stop_distance, entry_offset + take_distance)
        else:
            predicted_offsets = (entry_offset, entry_offset + stop_distance, entry_offset - take_distance)
        predicted_prices = [reference + offset * atr for offset in predicted_offsets]
        actual_prices = raw_price_targets[local_index]
        for field_index, field_name in enumerate(("entry", "stop_loss", "take_profit")):
            if price_masks[local_index, field_index]:
                absolute_errors[field_name].append(abs(float(predicted_prices[field_index]) - float(actual_prices[field_index])))
    for field_name, errors in absolute_errors.items():
        absolute_metrics[field_name] = {
            "sample_count": len(errors),
            "mae_price_units": float(np.mean(errors)) if errors else None,
        }
    return {
        "target_units": PRICE_TARGET_UNITS,
        "parameter_metrics": parameter_metrics,
        "combined_mae_atr": combined_mae,
        "absolute_price_metrics": absolute_metrics,
        "note": "Regression metrics compare predicted levels with supervised manual-trade targets; they are not a realized strategy backtest.",
    }


def _outcome_metrics(
    targets: np.ndarray,
    mask: np.ndarray,
    probabilities: np.ndarray,
) -> Dict[str, Any]:
    selected = np.asarray(mask, dtype=bool)
    if not np.any(selected):
        return {"available": False, "sample_count": 0, "reason": "No known TP/SL outcome labels are available in this split."}
    y = np.asarray(targets, dtype=np.int64)[selected]
    p = np.asarray(probabilities, dtype=np.float64)[selected]
    metrics = _calculate_metrics(y, p, threshold=0.5, calibration_bins=DEFAULT_CALIBRATION_BINS)
    return {"available": True, **metrics}


def _trade_performance_metrics(
    trade_results: Any,
    *,
    expected_model_version_id: Optional[str] = None,
    expected_identity: Optional[Mapping[str, str]] = None,
    expected_dataset_id: Optional[str] = None,
    expected_split: Optional[str] = None,
) -> Dict[str, Any]:
    """Summarize external simulation results without inferring fills from labels."""
    if trade_results is None:
        return {"available": False, "scope_verified": False, "reason": "No independent trade-backtest results were supplied."}
    metadata = trade_results if isinstance(trade_results, Mapping) else {}
    trades = metadata.get("trades") if isinstance(trade_results, Mapping) else trade_results
    if not isinstance(trades, Sequence) or isinstance(trades, (str, bytes)):
        raise EvaluationValidationError("trade_results must be a sequence or a mapping with a trades sequence.")
    if not trades:
        return {"available": False, "reason": "The supplied trade-backtest contains no trades."}

    normalized: List[Dict[str, Any]] = []
    for index, item in enumerate(trades):
        if not isinstance(item, Mapping):
            raise EvaluationValidationError(f"Trade result {index} must be a mapping.")
        raw_r = item.get("net_r", item.get("r_multiple", item.get("r")))
        raw_pnl = item.get("net_pnl", item.get("pnl"))
        r_value = None if raw_r is None else _finite_float(raw_r, f"trade_results[{index}].r_multiple")
        pnl_value = None if raw_pnl is None else _finite_float(raw_pnl, f"trade_results[{index}].pnl")
        if r_value is None and pnl_value is None:
            raise EvaluationValidationError(f"Trade result {index} must include net_r/r_multiple or net_pnl/pnl.")
        normalized.append({"r": r_value, "pnl": pnl_value})

    r_values = [item["r"] for item in normalized]
    pnl_values = [item["pnl"] for item in normalized]
    if all(value is not None for value in r_values):
        unit_name = "R_MULTIPLE"
        performance_values = np.asarray(r_values, dtype=np.float64)
    elif all(value is not None for value in pnl_values):
        unit_name = "PNL"
        performance_values = np.asarray(pnl_values, dtype=np.float64)
    else:
        raise EvaluationValidationError(
            "Trade results must use one consistent metric: either R multiples for every trade or PnL for every trade."
        )

    scope_checks: Dict[str, bool] = {}
    if expected_model_version_id is not None:
        scope_checks["model_version_id"] = str(metadata.get("model_version_id", "")) == str(expected_model_version_id)
    if expected_identity is not None:
        try:
            scope_checks["identity"] = _identity_dict(metadata.get("identity")) == dict(expected_identity)
        except EvaluationValidationError:
            scope_checks["identity"] = False
    if expected_dataset_id is not None:
        scope_checks["dataset_id"] = str(metadata.get("dataset_id", "")) == str(expected_dataset_id)
    if expected_split is not None:
        scope_checks["split"] = str(metadata.get("split", "")).strip().lower() == str(expected_split).strip().lower()
    scope_checks["backtest_complete"] = metadata.get("backtest_complete") is True
    scope_checks["chronological_order"] = metadata.get("chronological_order") is True
    scope_checks["transaction_costs_included"] = metadata.get("transaction_costs_included") is True
    scope_checks["no_lookahead_verified"] = metadata.get("no_lookahead_verified") is True
    scope_verified = bool(scope_checks) and all(scope_checks.values())

    wins = int(np.sum(performance_values > 0.0))
    losses = int(np.sum(performance_values < 0.0))
    breakeven = int(performance_values.size - wins - losses)
    gross_profit = float(np.sum(performance_values[performance_values > 0.0]))
    gross_loss = float(-np.sum(performance_values[performance_values < 0.0]))
    profit_factor = gross_profit / gross_loss if gross_loss > 0.0 else None
    expectancy = float(np.mean(performance_values))
    equity = np.cumsum(performance_values)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], equity)))[1:]
    drawdowns = peaks - equity
    max_drawdown = float(np.max(drawdowns)) if drawdowns.size else 0.0
    max_loss_streak = 0
    current_loss_streak = 0
    for value in performance_values:
        if value < 0:
            current_loss_streak += 1
            max_loss_streak = max(max_loss_streak, current_loss_streak)
        else:
            current_loss_streak = 0
    std = float(np.std(performance_values, ddof=1)) if performance_values.size > 1 else 0.0
    sharpe = float(np.mean(performance_values) / std * math.sqrt(performance_values.size)) if std > 0 else None

    report: Dict[str, Any] = {
        "available": True,
        "scope_verified": scope_verified,
        "scope_checks": scope_checks,
        "trade_count": int(performance_values.size),
        "value_unit": unit_name,
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "win_rate": float(wins / performance_values.size),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor,
        "net_result": float(np.sum(performance_values)),
        "expectancy_per_trade": expectancy,
        "maximum_drawdown": max_drawdown,
        "maximum_consecutive_losses": int(max_loss_streak),
        "sharpe_per_trade_annualization_free": sharpe,
    }
    if unit_name == "R_MULTIPLE":
        report["expectancy_r"] = expectancy
        report["maximum_drawdown_r"] = max_drawdown
        report["average_win_r"] = float(np.mean(performance_values[performance_values > 0])) if wins else None
        report["average_loss_r"] = float(np.mean(performance_values[performance_values < 0])) if losses else None
    else:
        report["expectancy_r"] = None
        report["maximum_drawdown_r"] = None
    return report


def _autonomous_approval_gate(
    metrics: Mapping[str, Any],
    policy: EvaluationPolicy,
    *,
    split: str,
    versioned_model: bool = False,
    trade_performance: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    reasons: List[str] = []
    action = metrics.get("action", {}) if isinstance(metrics.get("action"), Mapping) else {}
    price = metrics.get("price_levels", {}) if isinstance(metrics.get("price_levels"), Mapping) else {}
    trade = trade_performance if isinstance(trade_performance, Mapping) else {"available": False}
    sample_count = int(action.get("sample_count", 0))
    class_counts = action.get("class_counts", {})

    if split != "test":
        reasons.append("APPROVAL_REQUIRES_HELD_OUT_TEST_SPLIT")
    if not versioned_model:
        reasons.append("VERSIONED_MODEL_EVALUATION_REQUIRED")
    if sample_count < policy.minimum_samples:
        reasons.append("INSUFFICIENT_TEST_SAMPLE_COUNT")
    if sample_count < policy.minimum_calibration_samples:
        reasons.append("INSUFFICIENT_ACTION_CALIBRATION_SAMPLES")
    calibration = action.get("calibration", {})
    ece = calibration.get("expected_calibration_error") if isinstance(calibration, Mapping) else None
    maximum_gap = calibration.get("maximum_calibration_error") if isinstance(calibration, Mapping) else None
    if ece is None or float(ece) > policy.maximum_expected_calibration_error:
        reasons.append("ACTION_CONFIDENCE_CALIBRATION_ERROR_ABOVE_MAXIMUM")
    if maximum_gap is None or float(maximum_gap) > policy.maximum_calibration_gap:
        reasons.append("ACTION_CONFIDENCE_MAXIMUM_CALIBRATION_GAP_ABOVE_MAXIMUM")
    for action_name in ACTION_CLASSES:
        if int(class_counts.get(action_name, 0)) < policy.minimum_samples_per_action:
            reasons.append(f"INSUFFICIENT_{action_name}_TEST_SAMPLES")

    accuracy = action.get("accuracy")
    if accuracy is None or float(accuracy) < policy.minimum_action_accuracy:
        reasons.append("ACTION_ACCURACY_BELOW_MINIMUM")
    macro_f1 = action.get("macro_f1")
    if macro_f1 is None or float(macro_f1) < policy.minimum_action_macro_f1:
        reasons.append("ACTION_MACRO_F1_BELOW_MINIMUM")
    action_log_loss = action.get("multiclass_log_loss")
    if action_log_loss is None or float(action_log_loss) > policy.maximum_action_log_loss:
        reasons.append("ACTION_LOG_LOSS_ABOVE_MAXIMUM")
    price_mae = price.get("combined_mae_atr")
    if price_mae is None or float(price_mae) > policy.maximum_price_mae_atr:
        reasons.append("PRICE_LEVEL_MAE_ABOVE_MAXIMUM_OR_UNAVAILABLE")

    if policy.require_trade_backtest:
        if trade.get("available") is not True:
            reasons.append("INDEPENDENT_TRADE_BACKTEST_REQUIRED")
        else:
            if trade.get("scope_verified") is not True:
                reasons.append("TRADE_BACKTEST_SCOPE_OR_SIMULATION_ASSUMPTIONS_NOT_VERIFIED")
            if int(trade.get("trade_count", 0)) < policy.minimum_trade_count:
                reasons.append("INSUFFICIENT_BACKTEST_TRADE_COUNT")
            if trade.get("value_unit") != "R_MULTIPLE":
                reasons.append("R_MULTIPLE_RESULTS_REQUIRED_FOR_RISK_APPROVAL")
            profit_factor = trade.get("profit_factor")
            if profit_factor is None or float(profit_factor) < policy.minimum_profit_factor:
                reasons.append("PROFIT_FACTOR_BELOW_MINIMUM_OR_UNAVAILABLE")
            expectancy_r = trade.get("expectancy_r")
            if expectancy_r is None or float(expectancy_r) <= policy.minimum_expectancy_r:
                reasons.append("EXPECTANCY_R_NOT_ABOVE_MINIMUM")
            drawdown_r = trade.get("maximum_drawdown_r")
            if drawdown_r is None or float(drawdown_r) > policy.maximum_drawdown_r:
                reasons.append("MAXIMUM_DRAWDOWN_R_ABOVE_MAXIMUM_OR_UNAVAILABLE")

    return {
        "passed": not reasons,
        "approval_eligible": split == "test" and not reasons,
        "blocking_reasons": reasons,
        "policy": policy.to_dict(),
        "evaluated_split": split,
        "test_split_required": True,
        "versioned_model_required": True,
        "independent_trade_backtest_required": policy.require_trade_backtest,
        "calibration_was_fitted": False,
    }


def evaluate_autonomous_predictions(
    action_targets: Any,
    action_probabilities: Any,
    price_targets: Any,
    price_predictions: Any,
    *,
    price_target_masks: Any,
    outcome_targets: Optional[Any] = None,
    outcome_mask: Optional[Any] = None,
    outcome_probabilities: Optional[Any] = None,
    threshold: float = 0.50,
    calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    policy: Optional[EvaluationPolicy] = None,
    split: str = "test",
    trade_results: Any = None,
) -> Dict[str, Any]:
    """Evaluate autonomous action, price and optional outcome predictions."""
    selected_split = _normalise_split_name(split)
    if isinstance(calibration_bins, bool) or int(calibration_bins) < 2 or int(calibration_bins) > 100:
        raise EvaluationValidationError("calibration_bins must be an integer between 2 and 100.")
    try:
        actions = np.asarray(action_targets, dtype=np.int64).reshape(-1)
        probabilities = np.asarray(action_probabilities, dtype=np.float64)
        prices = np.asarray(price_targets, dtype=np.float64)
        predictions = np.asarray(price_predictions, dtype=np.float64)
        masks = np.asarray(price_target_masks, dtype=bool)
    except (TypeError, ValueError, OverflowError) as error:
        raise EvaluationValidationError("Autonomous prediction inputs must be numeric.") from error
    if prices.shape != (actions.size, 3) or predictions.shape != (actions.size, 3) or masks.shape != (actions.size, 3):
        raise EvaluationValidationError("Autonomous price targets, predictions and masks must have shape (samples, 3).")
    if not np.all(np.isfinite(prices)) or not np.all(np.isfinite(predictions)):
        raise EvaluationValidationError("Autonomous price prediction arrays contain non-finite values.")
    action_metrics = _autonomous_action_metrics(
        actions, probabilities, threshold=threshold, calibration_bins=int(calibration_bins)
    )
    parameter_targets = _price_parameter_targets(actions, prices)
    parameter_metrics = {}
    errors = []
    for column, name in enumerate(("entry_offset_atr", "stop_loss_distance_atr", "take_profit_distance_atr")):
        selected = masks[:, column]
        parameter_metrics[name] = _regression_summary(parameter_targets[selected, column], predictions[selected, column])
        if np.any(selected):
            errors.append(np.abs(parameter_targets[selected, column] - predictions[selected, column]))
    price_metrics = {
        "target_units": PRICE_TARGET_UNITS,
        "parameter_metrics": parameter_metrics,
        "combined_mae_atr": float(np.mean(np.concatenate(errors))) if errors else None,
    }

    outcome_report: Dict[str, Any]
    if outcome_targets is not None and outcome_mask is not None and outcome_probabilities is not None:
        outcome_target_values = np.asarray(outcome_targets, dtype=np.int64).reshape(-1)
        outcome_mask_values = np.asarray(outcome_mask, dtype=bool).reshape(-1)
        outcome_probability_values = np.asarray(outcome_probabilities, dtype=np.float64).reshape(-1)
        if not (outcome_target_values.size == outcome_mask_values.size == outcome_probability_values.size == actions.size):
            raise EvaluationValidationError("Outcome targets, masks and probabilities must align with action targets.")
        outcome_report = _outcome_metrics(
            outcome_target_values,
            outcome_mask_values,
            outcome_probability_values,
        )
    else:
        outcome_report = {"available": False, "sample_count": 0, "reason": "Outcome arrays were not supplied."}
    trade_report = _trade_performance_metrics(trade_results, expected_split=selected_split)
    metrics = {"action": action_metrics, "price_levels": price_metrics, "outcome": outcome_report, "trade_performance": trade_report}
    selected_policy = policy or EvaluationPolicy()
    gate = _autonomous_approval_gate(
        metrics, selected_policy, split=selected_split, versioned_model=False, trade_performance=trade_report
    )
    return {
        "schema_version": MODULE_SCHEMA_VERSION,
        "target": DATASET_TARGET_NAME,
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "split": selected_split,
        "evaluated_at": _utc_now(),
        "metrics": metrics,
        "approval_gate": gate,
        "calibration_status": "ASSESSED_NOT_CALIBRATED",
    }


def evaluate_autonomous_model(
    model: Any,
    scaler: Any,
    dataset: Mapping[str, Any],
    *,
    split: str = "test",
    threshold: float = 0.50,
    calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    policy: Optional[EvaluationPolicy] = None,
    identity: Optional[Any] = None,
    model_version_id: Optional[str] = None,
    trade_results: Any = None,
) -> Dict[str, Any]:
    """Evaluate the autonomous multi-head model on a chronological data split."""
    if not isinstance(dataset, Mapping):
        raise EvaluationValidationError("dataset must be a mapping.")
    selected_split = _normalise_split_name(split)
    declared_schema = str(dataset.get("model_target_schema", "")).strip().upper()
    model_schema = str(getattr(model, "model_target_schema", "")).strip().upper()
    if dataset.get("target") != MODEL_TARGET_SCHEMA or declared_schema != MODEL_TARGET_SCHEMA:
        raise EvaluationSchemaError("Dataset does not use the autonomous ACTION/ENTRY/SL/TP target schema.")
    if model_schema != MODEL_TARGET_SCHEMA:
        raise EvaluationSchemaError("Model does not use the autonomous ACTION/ENTRY/SL/TP target schema.")
    architecture_version = getattr(model, "architecture_version", None)
    if architecture_version is not None and int(architecture_version) != 5:
        raise EvaluationSchemaError("Model architecture version does not match autonomous format version 5.")

    resolved_identity = _validate_identity_match(dataset, identity)
    if resolved_identity is None:
        dataset_identity = dataset.get("identity")
        if dataset_identity is None:
            raise EvaluationValidationError("Autonomous evaluation requires a complete dataset identity.")
        resolved_identity = _identity_dict(dataset_identity)
    arrays = _autonomous_dataset_arrays(dataset)
    features = arrays["features"]
    selected_indices = arrays["splits"][selected_split]
    if selected_indices.size == 0:
        raise EvaluationValidationError(f"The dataset has no {selected_split} rows to evaluate.")

    _scaler_is_train_only(scaler)
    if int(getattr(model, "input_size", features.shape[1])) != features.shape[1]:
        raise EvaluationSchemaError("Model input width does not match the autonomous feature matrix.")
    scaler_names = tuple(str(item) for item in (getattr(scaler, "feature_names", ()) or ()))
    if scaler_names and scaler_names != arrays["feature_names"]:
        raise EvaluationSchemaError("Dataset feature order does not match the fitted scaler.")
    scaler_hash = str(getattr(scaler, "feature_schema_hash", "") or "")
    if scaler_hash and scaler_hash != arrays["feature_schema_hash"]:
        raise EvaluationSchemaError("Dataset feature schema hash does not match the fitted scaler.")

    scaled = scaling_engine.apply_scaler(
        features[selected_indices],
        scaler,
        feature_names=arrays["feature_names"],
        feature_schema=arrays["feature_schema"],
    )
    outputs = _run_autonomous_model(model, scaled)
    selected_actions = arrays["actions"][selected_indices]
    selected_prices = arrays["price_targets"][selected_indices]
    selected_masks = arrays["price_masks"][selected_indices]
    selected_outcomes = arrays["outcomes"][selected_indices]
    selected_outcome_mask = arrays["outcome_mask"][selected_indices]

    action_metrics = _autonomous_action_metrics(
        selected_actions,
        outputs["action_probabilities"],
        threshold=threshold,
        calibration_bins=int(calibration_bins),
    )
    price_metrics = _autonomous_price_metrics(
        selected_actions,
        selected_prices,
        selected_masks,
        outputs["price_parameters"],
        arrays["raw_prices"][selected_indices],
        arrays["sample_metadata"],
        selected_indices,
    )
    outcome_report = _outcome_metrics(
        selected_outcomes,
        selected_outcome_mask,
        outputs["outcome_probabilities"],
    )
    trade_report = _trade_performance_metrics(
        trade_results,
        expected_model_version_id=model_version_id,
        expected_identity=resolved_identity,
        expected_dataset_id=str(dataset.get("dataset_id", "")),
        expected_split=selected_split,
    )
    metrics = {
        "action": action_metrics,
        "price_levels": price_metrics,
        "outcome": outcome_report,
        "trade_performance": trade_report,
    }
    selected_policy = policy or EvaluationPolicy()
    gate = _autonomous_approval_gate(
        metrics,
        selected_policy,
        split=selected_split,
        versioned_model=False,
        trade_performance=trade_report,
    )

    decisions = arrays["decision_times"][selected_indices]
    known_times = arrays["available_times"][selected_indices]
    sample_digest = hashlib.sha256(
        json.dumps(selected_indices.astype(int).tolist(), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": MODULE_SCHEMA_VERSION,
        "target": DATASET_TARGET_NAME,
        "model_target_schema": MODEL_TARGET_SCHEMA,
        "split": selected_split,
        "evaluated_at": _utc_now(),
        "model_version_id": str(model_version_id) if model_version_id else None,
        "dataset_id": str(dataset.get("dataset_id", "")),
        "identity": resolved_identity,
        "feature_count": int(features.shape[1]),
        "feature_schema_hash": arrays["feature_schema_hash"],
        "scaler_fit_scope": str(getattr(scaler, "fit_scope", "")),
        "scaler_fit_sample_count": int(getattr(scaler, "fit_sample_count", 0)),
        "evaluated_decision_time_range": {"start": int(np.min(decisions)), "end": int(np.max(decisions))},
        "label_available_time_range": {"start": int(np.min(known_times)), "end": int(np.max(known_times))},
        "sample_indices_sha256": sample_digest,
        "metrics": metrics,
        "approval_gate": gate,
        "calibration_status": "ASSESSED_NOT_CALIBRATED",
        "evaluation_scope": "MODEL_PREDICTIONS_AND_SUPERVISED_PRICE_TARGETS",
        "realized_trade_backtest_available": bool(trade_report.get("available")),
    }


# ============================================================================
# DATASET AND MODEL EVALUATION
# ============================================================================

def evaluate_predictions(
    targets: Any,
    probabilities: Any,
    *,
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
    calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    policy: Optional[EvaluationPolicy] = None,
    split: str = "test",
) -> Dict[str, Any]:
    """Calculate classification, probability and calibration metrics without fitting."""
    threshold_value = _finite_float(threshold, "threshold")
    if not 0.0 < threshold_value < 1.0:
        raise EvaluationValidationError("threshold must be strictly between 0 and 1.")
    if isinstance(calibration_bins, bool) or int(calibration_bins) < 2 or int(calibration_bins) > 100:
        raise EvaluationValidationError("calibration_bins must be an integer between 2 and 100.")
    try:
        target_array = np.asarray(targets, dtype=np.int64).reshape(-1)
        probability_array = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as error:
        raise EvaluationValidationError("targets and probabilities must be numeric sequences.") from error
    selected_policy = policy or EvaluationPolicy()
    selected_split = _normalise_split_name(split)
    metrics = _calculate_metrics(
        target_array,
        probability_array,
        threshold=threshold_value,
        calibration_bins=int(calibration_bins),
    )
    gate = _approval_gate(metrics, selected_policy, split=selected_split)
    return {
        "schema_version": MODULE_SCHEMA_VERSION,
        "target": LEGACY_DATASET_TARGET_NAME,
        "model_target_schema": LEGACY_MODEL_TARGET_SCHEMA,
        "split": selected_split,
        "evaluated_at": _utc_now(),
        "metrics": metrics,
        "approval_gate": gate,
        "calibration_status": "ASSESSED_NOT_CALIBRATED",
    }


def evaluate_model(
    model: Any,
    scaler: Any,
    dataset: Mapping[str, Any],
    *,
    split: str = "test",
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
    calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    policy: Optional[EvaluationPolicy] = None,
    identity: Optional[Any] = None,
    model_version_id: Optional[str] = None,
    trade_results: Any = None,
) -> Dict[str, Any]:
    """Evaluate a legacy binary or autonomous multi-output model."""
    if not isinstance(dataset, Mapping):
        raise EvaluationValidationError("dataset must be a mapping.")
    if str(dataset.get("target", "")).strip().upper() == MODEL_TARGET_SCHEMA:
        return evaluate_autonomous_model(
            model,
            scaler,
            dataset,
            split=split,
            threshold=threshold,
            calibration_bins=calibration_bins,
            policy=policy,
            identity=identity,
            model_version_id=model_version_id,
            trade_results=trade_results,
        )
    selected_split = _normalise_split_name(split)
    expected_schema = str(dataset.get("model_target_schema", LEGACY_MODEL_TARGET_SCHEMA)).strip().upper()
    if dataset.get("target") != LEGACY_DATASET_TARGET_NAME or expected_schema not in {LEGACY_MODEL_TARGET_SCHEMA, "TP_BEFORE_SL"}:
        raise EvaluationSchemaError("Dataset does not use the legacy TP-before-SL binary target schema.")
    model_schema = str(getattr(model, "model_target_schema", LEGACY_MODEL_TARGET_SCHEMA)).strip().upper()
    if model_schema not in {LEGACY_MODEL_TARGET_SCHEMA, "TP_BEFORE_SL"}:
        raise EvaluationSchemaError("Model does not use the legacy TP-before-SL binary target schema.")

    resolved_identity = _validate_identity_match(dataset, identity)
    features, targets, feature_names, splits = _dataset_arrays(dataset)
    selected_indices = splits[selected_split]
    if selected_indices.size == 0:
        raise EvaluationValidationError(f"The dataset has no {selected_split} rows to evaluate.")

    _scaler_is_train_only(scaler)
    if int(getattr(model, "input_size", features.shape[1])) != features.shape[1]:
        raise EvaluationSchemaError("Model input width does not match the dataset feature width.")
    scaler_names = tuple(getattr(scaler, "feature_names", ()) or ())
    if scaler_names and scaler_names != feature_names:
        raise EvaluationSchemaError("Dataset feature order does not match the trained scaler.")
    scaler_hash = getattr(scaler, "feature_schema_hash", None)
    feature_schema = dataset.get("feature_schema", {})
    dataset_hash = feature_schema.get("sha256") if isinstance(feature_schema, Mapping) else None
    dataset_hash = dataset_hash or dataset.get("feature_schema_hash")
    if scaler_hash and dataset_hash and str(scaler_hash) != str(dataset_hash):
        raise EvaluationSchemaError("Dataset feature schema hash does not match the trained scaler.")

    scaled = scaling_engine.apply_scaler(
        features[selected_indices],
        scaler,
        feature_names=feature_names,
    )
    probabilities = _extract_probabilities(model, scaled)
    selected_targets = targets[selected_indices]
    selected_policy = policy or EvaluationPolicy()
    report = evaluate_predictions(
        selected_targets,
        probabilities,
        threshold=threshold,
        calibration_bins=calibration_bins,
        policy=selected_policy,
        split=selected_split,
    )

    sample_metadata = dataset.get("sample_metadata", [])
    label_metadata = dataset.get("label_metadata", [])
    selected_decisions = [int(sample_metadata[int(index)]["decision_time"]) for index in selected_indices]
    selected_known_times = [int(label_metadata[int(index)]["outcome_known_at"]) for index in selected_indices]
    report.update(
        {
            "model_version_id": str(model_version_id) if model_version_id else None,
            "dataset_id": str(dataset.get("dataset_id", "")),
            "identity": resolved_identity,
            "feature_count": int(features.shape[1]),
            "feature_schema_hash": str(dataset_hash) if dataset_hash else None,
            "scaler_fit_scope": str(getattr(scaler, "fit_scope", "")),
            "scaler_fit_sample_count": int(getattr(scaler, "fit_sample_count", 0)),
            "evaluated_decision_time_range": {
                "start": min(selected_decisions),
                "end": max(selected_decisions),
            },
            "label_outcome_known_time_range": {
                "start": min(selected_known_times),
                "end": max(selected_known_times),
            },
            "sample_indices_sha256": hashlib.sha256(
                json.dumps(selected_indices.astype(int).tolist(), separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
    )
    return report


# ============================================================================
# VERSIONED EVALUATION AND APPROVAL
# ============================================================================

def _load_identity(market: str, identity: Any) -> Any:
    if memory_engine is None:
        raise EvaluationDependencyError("engine.memory is unavailable.")
    resolver = getattr(memory_engine, "_resolve_memory_identity", None)
    if callable(resolver):
        return resolver(market, identity=identity)
    return identity


def evaluate_model_version(
    market: str,
    model_version_id: str,
    *,
    identity: Any,
    policy: Optional[EvaluationPolicy] = None,
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
    calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    split: str = "test",
    approve_if_passed: bool = False,
    evaluation_version_id: Optional[str] = None,
    trade_results: Any = None,
) -> Dict[str, Any]:
    """Evaluate and persist one customer-isolated model version."""
    if memory_engine is None:
        raise EvaluationDependencyError("engine.memory is required for model evaluation.")
    selected_model_id = str(model_version_id).strip()
    if not selected_model_id:
        raise EvaluationValidationError("model_version_id cannot be empty.")
    selected_split = _normalise_split_name(split)
    if approve_if_passed and selected_split != "test":
        raise EvaluationValidationError("A model can only be approved from the held-out test split.")

    resolved_identity = _load_identity(str(market), identity)
    expected_identity = _identity_dict(resolved_identity)
    model, scaler, checkpoint = memory_engine.load_model(
        str(market),
        identity=resolved_identity,
        version_id=selected_model_id,
        require_approved=False,
    )
    if not isinstance(checkpoint, Mapping):
        raise EvaluationSchemaError("Loaded model checkpoint is malformed.")
    if checkpoint.get("identity") != expected_identity:
        raise PermissionError("Model checkpoint belongs to a different TradingBot.")
    if str(checkpoint.get("market", "")).upper() != expected_identity["market"]:
        raise EvaluationSchemaError("Model checkpoint market does not match its identity.")
    if str(checkpoint.get("model_version_id") or "") != selected_model_id:
        raise EvaluationSchemaError("Loaded checkpoint does not match the requested model version.")

    loaded_path = checkpoint.get("loaded_from")
    if not loaded_path:
        raise EvaluationSchemaError("Loaded checkpoint has no verified storage path.")
    model_artifact_hash = _sha256_file(loaded_path)

    training_summary = checkpoint.get("training_summary", {})
    if not isinstance(training_summary, Mapping):
        raise EvaluationSchemaError("Model training summary is malformed.")
    checkpoint_schema = str(
        training_summary.get("model_target_schema")
        or checkpoint.get("model_target_schema")
        or checkpoint.get("target_schema")
        or ""
    ).strip().upper()
    if checkpoint_schema not in {MODEL_TARGET_SCHEMA, LEGACY_MODEL_TARGET_SCHEMA, "TP_BEFORE_SL"}:
        raise EvaluationSchemaError("Requested model uses an unsupported target schema.")
    is_autonomous = checkpoint_schema == MODEL_TARGET_SCHEMA

    dataset_version_id = checkpoint.get("dataset_version_id")
    if not dataset_version_id:
        raise EvaluationSchemaError("Model checkpoint does not reference its immutable training dataset.")
    validation_available = training_summary.get("validation_available") is True
    dataset = memory_engine.load_training_dataset(
        str(dataset_version_id),
        identity=resolved_identity,
        require_approved=False,
    )
    if not isinstance(dataset, Mapping):
        raise EvaluationSchemaError("Stored training dataset is malformed.")
    if _identity_dict(dataset.get("identity")) != expected_identity:
        raise PermissionError("Training dataset belongs to a different TradingBot.")

    expected_dataset_target = MODEL_TARGET_SCHEMA if is_autonomous else LEGACY_DATASET_TARGET_NAME
    if str(dataset.get("target", "")).strip().upper() != expected_dataset_target:
        raise EvaluationSchemaError("Model checkpoint and training dataset target schemas do not match.")

    report = evaluate_model(
        model,
        scaler,
        dataset,
        split=selected_split,
        threshold=threshold,
        calibration_bins=calibration_bins,
        policy=policy,
        identity=resolved_identity,
        model_version_id=selected_model_id,
        trade_results=trade_results,
    )
    selected_policy = policy or EvaluationPolicy()
    if is_autonomous:
        versioned_gate = _autonomous_approval_gate(
            report["metrics"],
            selected_policy,
            split=selected_split,
            versioned_model=True,
            trade_performance=report["metrics"].get("trade_performance"),
        )
    else:
        versioned_gate = _approval_gate(
            report["metrics"],
            selected_policy,
            split=selected_split,
            versioned_model=True,
        )
    if not validation_available:
        versioned_gate["blocking_reasons"].append("MODEL_TRAINING_DID_NOT_USE_VALIDATION_SPLIT")
        versioned_gate["passed"] = False
        versioned_gate["approval_eligible"] = False
    report["approval_gate"] = versioned_gate

    version_record = checkpoint.get("version_record")
    model_status = str(version_record.get("status", "DRAFT")) if isinstance(version_record, Mapping) else str(checkpoint.get("model_version_status", "DRAFT"))
    selected_evaluation_id = _safe_evaluation_id(evaluation_version_id or _generated_id("evaluation"))
    report.update({
        "evaluation_id": selected_evaluation_id,
        "created_at": _utc_now(),
        "market": expected_identity["market"],
        "identity": expected_identity,
        "model_version_id": selected_model_id,
        "model_version_status_before_evaluation": model_status,
        "model_artifact_sha256": model_artifact_hash,
        "dataset_version_id": str(dataset_version_id),
        "scaler_version_id": checkpoint.get("scaler_version_id"),
        "training_validation_available": validation_available,
        "evaluation_storage": "RUNTIME",
        "model_target_schema": checkpoint_schema,
    })

    evaluation_artifact = _persist_evaluation_report(report, identity=resolved_identity)
    report["evaluation_artifact"] = evaluation_artifact

    approval_result = None
    if approve_if_passed:
        gate = report["approval_gate"]
        if gate.get("approval_eligible") is True and gate.get("passed") is True:
            approval_result = memory_engine.approve_model_version(
                selected_model_id,
                identity=resolved_identity,
                validation_metadata={
                    "passed": True,
                    "evaluation_passed": True,
                    "evaluation_version_id": selected_evaluation_id,
                    "evaluation_artifact_sha256": evaluation_artifact["sha256"],
                    "model_artifact_sha256": model_artifact_hash,
                    "evaluated_split": selected_split,
                    "model_target_schema": checkpoint_schema,
                    "metrics": report["metrics"],
                    "policy": gate["policy"],
                },
                reason="Model passed the independent held-out test evaluation gate.",
            )
        else:
            report["approval_blocked"] = True
            report["approval_blocking_reasons"] = list(gate.get("blocking_reasons", []))

    if approval_result is not None:
        report["model_approval"] = approval_result.to_dict() if callable(getattr(approval_result, "to_dict", None)) else approval_result
    else:
        report["model_approval"] = {
            "approved": False,
            "status": model_status,
            "reason": "Approval was not requested or the evaluation gate did not pass.",
        }
    return report

def approve_evaluated_model(
    model_version_id: str,
    evaluation_report: Mapping[str, Any],
    *,
    identity: Any,
    reason: str = "Model passed the independent held-out test evaluation gate.",
) -> Any:
    """
    Approve a model only after verifying its persisted RUNTIME evaluation,
    exact TradingBot identity and unchanged model checkpoint.
    """

    if memory_engine is None:
        raise EvaluationDependencyError(
            "engine.memory is unavailable."
        )

    if not isinstance(evaluation_report, Mapping):
        raise EvaluationValidationError(
            "evaluation_report must be a mapping."
        )

    selected_model_id = str(
        model_version_id
    ).strip()

    if not selected_model_id:
        raise EvaluationValidationError(
            "model_version_id cannot be empty."
        )

    resolved_identity = _load_identity(
        str(_identity_dict(identity)["market"]),
        identity,
    )

    expected_identity = _identity_dict(
        resolved_identity
    )

    evaluation_id = _safe_evaluation_id(
        evaluation_report.get("evaluation_id")
    )

    # ========================================================================
    # LOAD AND VERIFY THE PERSISTED EVALUATION
    # ========================================================================

    stored_report, artifact_info = _load_evaluation_report(
        evaluation_id,
        identity=resolved_identity,
    )

    if str(stored_report.get("model_version_id", "")) != selected_model_id:
        raise EvaluationSchemaError(
            "Persisted evaluation references a different model version."
        )

    stored_target_schema = str(stored_report.get("model_target_schema", "")).strip().upper()
    if stored_target_schema not in {MODEL_TARGET_SCHEMA, LEGACY_MODEL_TARGET_SCHEMA, "TP_BEFORE_SL"}:
        raise EvaluationSchemaError(
            "Persisted evaluation target schema is incompatible."
        )

    if stored_report.get("identity") != expected_identity:
        raise PermissionError(
            "Persisted evaluation belongs to a different TradingBot."
        )

    # ========================================================================
    # PREVENT APPROVAL USING A MODIFIED IN-MEMORY REPORT
    # ========================================================================

    supplied_report = dict(evaluation_report)

    # These fields are added after the immutable evaluation report is saved.
    supplied_report.pop("evaluation_artifact", None)
    supplied_report.pop("model_approval", None)
    supplied_report.pop("approval_blocked", None)
    supplied_report.pop("approval_blocking_reasons", None)

    if (
        _canonical_evaluation_json(supplied_report)
        != _canonical_evaluation_json(stored_report)
    ):
        raise EvaluationSchemaError(
            "The supplied evaluation report differs from its persisted RUNTIME record."
        )

    # ========================================================================
    # VERIFY THE HELD-OUT TEST GATE
    # ========================================================================

    gate = stored_report.get(
        "approval_gate"
    )

    if not isinstance(gate, Mapping):
        raise EvaluationValidationError(
            "Persisted evaluation has no valid approval gate."
        )

    if (
        gate.get("evaluated_split") != "test"
        or gate.get("passed") is not True
        or gate.get("approval_eligible") is not True
    ):
        raise EvaluationValidationError(
            "Model approval is blocked because the held-out test gate did not pass."
        )

    if str(stored_report.get("split")) != "test":
        raise EvaluationValidationError(
            "Model approval requires a held-out test evaluation."
        )

    # ========================================================================
    # VERIFY THE CURRENT MODEL CHECKPOINT
    # ========================================================================

    _model, _scaler, checkpoint = memory_engine.load_model(
        expected_identity["market"],
        identity=resolved_identity,
        version_id=selected_model_id,
        require_approved=False,
    )

    if checkpoint.get("identity") != expected_identity:
        raise PermissionError(
            "Model checkpoint belongs to a different TradingBot."
        )

    if str(checkpoint.get("model_version_id", "")) != selected_model_id:
        raise EvaluationSchemaError(
            "Loaded checkpoint does not match the evaluation model version."
        )

    current_model_hash = _sha256_file(
        checkpoint.get("loaded_from")
    )

    expected_model_hash = str(
        stored_report.get("model_artifact_sha256") or ""
    )

    if (
        not expected_model_hash
        or current_model_hash != expected_model_hash
    ):
        raise EvaluationSchemaError(
            "Model checkpoint changed after its evaluation."
        )

    # ========================================================================
    # APPROVE MODEL THROUGH THE CURRENT MEMORY API
    # ========================================================================

    return memory_engine.approve_model_version(
        selected_model_id,
        identity=resolved_identity,
        validation_metadata={
            "passed": True,
            "evaluation_passed": True,

            "evaluation_version_id": evaluation_id,

            "evaluation_artifact_sha256": artifact_info["sha256"],

            "model_artifact_sha256": current_model_hash,

            "evaluated_split": "test",

            "model_target_schema": stored_target_schema,

            "metrics": stored_report.get("metrics"),

            "policy": gate.get("policy"),

        },
        reason=reason,
    )

    
# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "MODULE_SCHEMA_VERSION",
    "MODEL_TARGET_SCHEMA",
    "DATASET_TARGET_NAME",
    "LEGACY_MODEL_TARGET_SCHEMA",
    "LEGACY_DATASET_TARGET_NAME",
    "ACTION_CLASSES",
    "ACTION_TO_INDEX",
    "INDEX_TO_ACTION",
    "PRICE_TARGET_FIELDS",
    "PRICE_TARGET_UNITS",
    "EVALUATION_ARTIFACT_TYPE",
    "DEFAULT_CLASSIFICATION_THRESHOLD",
    "DEFAULT_CALIBRATION_BINS",
    "EvaluationError",
    "EvaluationValidationError",
    "EvaluationDependencyError",
    "EvaluationSchemaError",
    "EvaluationPolicy",
    "evaluate_predictions",
    "evaluate_autonomous_predictions",
    "evaluate_autonomous_model",
    "evaluate_model",
    "evaluate_model_version",
    "approve_evaluated_model",
]
