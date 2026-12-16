"""Train-only feature scaling for the Spectline numerical dataset pipeline."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

SCALING_SCHEMA_VERSION = 3
LEGACY_SCALING_SCHEMA_VERSION = 1
DEFAULT_SCALING_METHOD = "standard"
SUPPORTED_SCALING_METHODS = ("standard", "robust")
DEFAULT_CLIP_VALUE = 10.0
MIN_SCALE = 1e-8


# ============================================================================
# ERRORS AND DATA TYPES
# ============================================================================

class ScalingError(RuntimeError):
    """Base exception for feature scaling errors."""


class ScalingValidationError(ScalingError, ValueError):
    """Raised when a feature matrix or scaler violates the scaling contract."""


@dataclass
class FeatureScaler:
    """Persistable feature scaling statistics fitted on training rows only."""

    mean: np.ndarray
    std: np.ndarray
    feature_names: Tuple[str, ...] = ()
    passthrough_mask: Optional[np.ndarray] = None
    constant_mask: Optional[np.ndarray] = None
    method: str = DEFAULT_SCALING_METHOD
    clip_value: Optional[float] = DEFAULT_CLIP_VALUE
    feature_schema_hash: Optional[str] = None
    fit_dataset_id: Optional[str] = None
    fit_sample_count: int = 0
    fit_indices_hash: Optional[str] = None
    fit_scope: str = "TRAIN_SPLIT_ONLY"
    feature_schema_version: Optional[int] = None
    feature_schema_kind: Optional[str] = None
    timeframe_order: Tuple[str, ...] = ()
    feature_dtype: str = "float32"
    schema_version: int = SCALING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float64).reshape(-1)
        self.std = np.asarray(self.std, dtype=np.float64).reshape(-1)
        if self.mean.size == 0 or self.std.size == 0:
            raise ScalingValidationError("Scaler statistics cannot be empty.")
        if self.mean.shape != self.std.shape:
            raise ScalingValidationError("Scaler mean and scale arrays must have equal shapes.")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.std)):
            raise ScalingValidationError("Scaler statistics must be finite.")
        if np.any(self.std <= 0.0):
            raise ScalingValidationError("Every scaler scale value must be positive.")

        if isinstance(self.feature_names, (str, bytes)):
            raise ScalingValidationError("feature_names must be a sequence of names.")
        self.feature_names = tuple(str(item).strip() for item in self.feature_names)
        if self.feature_names and len(self.feature_names) != self.mean.size:
            raise ScalingValidationError("Feature name count does not match scaler width.")

        if self.passthrough_mask is None:
            self.passthrough_mask = np.zeros(self.mean.size, dtype=bool)
        else:
            self.passthrough_mask = np.asarray(self.passthrough_mask, dtype=bool).reshape(-1)
        if self.passthrough_mask.size != self.mean.size:
            raise ScalingValidationError("Passthrough mask width does not match scaler width.")

        if self.constant_mask is None:
            self.constant_mask = np.zeros(self.mean.size, dtype=bool)
        else:
            self.constant_mask = np.asarray(self.constant_mask, dtype=bool).reshape(-1)
        if self.constant_mask.size != self.mean.size:
            raise ScalingValidationError("Constant mask width does not match scaler width.")

        self.method = str(self.method).strip().lower()
        if self.method not in SUPPORTED_SCALING_METHODS:
            raise ScalingValidationError("Unsupported scaling method: " + self.method)
        if self.clip_value is not None:
            self.clip_value = float(self.clip_value)
            if not math.isfinite(self.clip_value) or self.clip_value <= 0.0:
                raise ScalingValidationError("clip_value must be a finite positive number or None.")
        self.fit_sample_count = int(self.fit_sample_count)
        if self.fit_sample_count < 0:
            raise ScalingValidationError("fit_sample_count cannot be negative.")
        self.fit_scope = str(self.fit_scope).strip().upper()
        if self.fit_scope not in {"TRAIN_SPLIT_ONLY", "CALLER_SUPPLIED_ROWS"}:
            raise ScalingValidationError("Unsupported scaler fit_scope.")
        if self.feature_schema_hash is not None:
            self.feature_schema_hash = str(self.feature_schema_hash).strip().lower()
            if self.feature_schema_hash and (
                len(self.feature_schema_hash) != 64
                or any(character not in "0123456789abcdef" for character in self.feature_schema_hash)
            ):
                raise ScalingValidationError("feature_schema_hash must be a SHA-256 hexadecimal digest.")
            if not self.feature_schema_hash:
                self.feature_schema_hash = None
        if self.feature_names and self.feature_schema_hash:
            expected_hash = _feature_schema_hash(self.feature_names)
            if expected_hash != self.feature_schema_hash:
                raise ScalingValidationError("Feature names do not match feature_schema_hash.")
        if self.feature_schema_version is not None:
            self.feature_schema_version = int(self.feature_schema_version)
            if self.feature_schema_version <= 0:
                raise ScalingValidationError("feature_schema_version must be positive.")
        if self.feature_schema_kind is not None:
            self.feature_schema_kind = str(self.feature_schema_kind).strip().upper() or None
        if isinstance(self.timeframe_order, (str, bytes)):
            raise ScalingValidationError("timeframe_order must be a sequence of timeframe names.")
        self.timeframe_order = tuple(str(item).strip().upper() for item in (self.timeframe_order or ()))
        if any(not item for item in self.timeframe_order) or len(set(self.timeframe_order)) != len(self.timeframe_order):
            raise ScalingValidationError("timeframe_order contains an empty or duplicate value.")
        self.feature_dtype = str(self.feature_dtype).strip().lower()
        if self.feature_dtype not in {"float32", "float64"}:
            raise ScalingValidationError("feature_dtype must be float32 or float64.")
        self.schema_version = int(self.schema_version)
        if self.schema_version <= 0:
            raise ScalingValidationError("schema_version must be positive.")

    @property
    def scale(self) -> np.ndarray:
        """Return the scale vector under the conventional scaler attribute name."""
        return self.std

    @property
    def feature_count(self) -> int:
        """Return the number of features represented by this scaler."""
        return int(self.mean.size)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible representation of the fitted scaler."""
        return {
            "schema_version": self.schema_version,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "feature_names": list(self.feature_names),
            "passthrough_mask": self.passthrough_mask.astype(bool).tolist(),
            "constant_mask": self.constant_mask.astype(bool).tolist(),
            "method": self.method,
            "clip_value": self.clip_value,
            "feature_schema_hash": self.feature_schema_hash,
            "fit_dataset_id": self.fit_dataset_id,
            "fit_sample_count": self.fit_sample_count,
            "fit_indices_hash": self.fit_indices_hash,
            "fit_scope": self.fit_scope,
            "feature_schema_version": self.feature_schema_version,
            "feature_schema_kind": self.feature_schema_kind,
            "timeframe_order": list(self.timeframe_order),
            "feature_dtype": self.feature_dtype,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FeatureScaler":
        """Restore a scaler from its serialized mapping."""
        if not isinstance(value, Mapping):
            raise ScalingValidationError("Serialized scaler must be a mapping.")
        required = ("mean", "std")
        missing = [name for name in required if name not in value]
        if missing:
            raise ScalingValidationError("Serialized scaler is missing: " + ", ".join(missing))
        return cls(
            mean=np.asarray(value["mean"], dtype=np.float64),
            std=np.asarray(value["std"], dtype=np.float64),
            feature_names=tuple(value.get("feature_names", ())),
            passthrough_mask=value.get("passthrough_mask"),
            constant_mask=value.get("constant_mask"),
            method=str(value.get("method", DEFAULT_SCALING_METHOD)),
            clip_value=value.get("clip_value", DEFAULT_CLIP_VALUE),
            feature_schema_hash=value.get("feature_schema_hash"),
            fit_dataset_id=value.get("fit_dataset_id"),
            fit_sample_count=int(value.get("fit_sample_count", 0)),
            fit_indices_hash=value.get("fit_indices_hash"),
            fit_scope=str(value.get("fit_scope", "TRAIN_SPLIT_ONLY")),
            feature_schema_version=value.get("feature_schema_version"),
            feature_schema_kind=value.get("feature_schema_kind"),
            timeframe_order=tuple(value.get("timeframe_order") or ()),
            feature_dtype=str(value.get("feature_dtype", "float32")),
            schema_version=int(value.get("schema_version", LEGACY_SCALING_SCHEMA_VERSION)),
        )


# ============================================================================
# FEATURE SCHEMA HELPERS
# ============================================================================

def _finite_matrix(features: Any, *, allow_empty_rows: bool = False) -> np.ndarray:
    try:
        matrix = np.asarray(features, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ScalingValidationError("Features must be convertible to a numeric matrix.") from error
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ScalingValidationError("Features must be a one- or two-dimensional array.")
    if matrix.shape[1] == 0:
        raise ScalingValidationError("Feature matrix must contain at least one column.")
    if matrix.shape[0] == 0 and not allow_empty_rows:
        raise ScalingValidationError("Feature matrix must contain at least one row.")
    if not np.all(np.isfinite(matrix)):
        raise ScalingValidationError("Feature matrix contains NaN or infinity.")
    return matrix


def _feature_schema_hash(feature_names: Sequence[str]) -> Optional[str]:
    if not feature_names:
        return None
    payload = "\n".join(str(item) for item in feature_names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_passthrough_feature(name: str) -> bool:
    """Return whether a feature must retain its original categorical value.

    Continuous market, Price Action and user-profile measurements are scaled.
    Binary indicators, direction codes, categorical setup fields and validity
    masks are kept unchanged so their meaning is not distorted by centering.
    """
    normalized = str(name).strip().lower()
    passthrough_prefixes = (
        "setup.direction_",
        "setup.setup_timeframe.",
        "setup.entry_timeframe.",
        "setup.resolution_timeframe.",
        "market.pattern_hash_",
        "market.event_hash_",
        "market.timeframe_available.",
    )
    if normalized.startswith(passthrough_prefixes):
        return True

    # Availability and validity masks are explicit categorical inputs.
    if normalized.endswith((
        "_available",
        "_time_available",
        ".available",
        ".valid",
        "_valid",
        ".mask",
        "_mask",
    )):
        return True

    parts = normalized.split(".")
    terminal_name = parts[-1]

    # Price Action one-hot and event-presence indicators.
    if terminal_name.startswith(("type_", "event_")):
        return True
    if terminal_name.endswith(("_presence", "_candidate", "_is_manual")):
        return True

    # Direction is encoded as -1, 0 or +1 and must not be standardized.
    if terminal_name in {
        "body_direction",
        "atr_warmup_complete",
        "market_higher_high",
        "market_lower_high",
        "market_higher_low",
        "market_lower_low",
        "market_uptrend_candidate",
        "market_downtrend_candidate",
        "market_range_candidate",
        "nearest_support_is_manual",
        "nearest_resistance_is_manual",
    }:
        return True

    # In the existing 20-value market timeframe block, indices 15 and 16
    # represent the binary breakout_up and breakout_down indicators.
    if len(parts) == 3 and parts[0] == "market":
        if parts[2] in {"feature_15", "feature_16"}:
            return True

    return False


def build_passthrough_mask(feature_names: Sequence[str]) -> np.ndarray:
    """Identify categorical, directional, binary and validity features to preserve."""
    if isinstance(feature_names, (str, bytes)):
        raise ScalingValidationError("feature_names must be a sequence of names.")
    return np.asarray([_is_passthrough_feature(str(name)) for name in feature_names], dtype=bool)


def _normalize_feature_names(
    feature_names: Optional[Sequence[str]],
    feature_count: int,
) -> Tuple[str, ...]:
    if feature_names is None:
        return ()
    if isinstance(feature_names, (str, bytes)):
        raise ScalingValidationError("feature_names must be a sequence of strings.")
    names = tuple(str(item).strip() for item in feature_names)
    if len(names) != feature_count:
        raise ScalingValidationError(
            f"Feature name count {len(names)} does not match matrix width {feature_count}."
        )
    if any(not name for name in names):
        raise ScalingValidationError("Feature names cannot be empty.")
    if len(set(names)) != len(names):
        raise ScalingValidationError("Feature names must be unique.")
    return names



def _validity_feature_pairs(
    feature_names: Sequence[str],
    matrix: np.ndarray,
) -> Dict[int, int]:
    """Map each value column to its matching ``.valid`` mask column."""
    if not feature_names:
        return {}

    index_by_name = {str(name): index for index, name in enumerate(feature_names)}
    pairs: Dict[int, int] = {}
    for mask_index, mask_name in enumerate(feature_names):
        normalized_name = str(mask_name)
        if not normalized_name.endswith(".valid"):
            continue
        value_name = normalized_name[:-6]
        value_index = index_by_name.get(value_name)
        if value_index is None:
            continue

        mask_values = matrix[:, mask_index]
        binary_mask = np.isclose(mask_values, 0.0, atol=1e-6) | np.isclose(
            mask_values, 1.0, atol=1e-6
        )
        if not np.all(binary_mask):
            raise ScalingValidationError(
                f"Validity mask {normalized_name} must contain only 0 or 1."
            )
        pairs[value_index] = mask_index

    return pairs


# ============================================================================
# FITTING
# ============================================================================

def _fit_statistics(
    matrix: np.ndarray,
    *,
    method: str,
    passthrough_mask: np.ndarray,
    validity_pairs: Optional[Mapping[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    normalized_method = str(method).strip().lower()
    if normalized_method not in SUPPORTED_SCALING_METHODS:
        raise ScalingValidationError(
            "Unsupported scaling method. Expected one of: " + ", ".join(SUPPORTED_SCALING_METHODS)
        )

    if normalized_method == "standard":
        center = np.mean(matrix, axis=0, dtype=np.float64)
        raw_scale = np.std(matrix, axis=0, dtype=np.float64, ddof=0)
    else:
        center = np.median(matrix, axis=0)
        q25 = np.percentile(matrix, 25.0, axis=0)
        q75 = np.percentile(matrix, 75.0, axis=0)
        iqr_scale = (q75 - q25) / 1.349
        median_absolute_deviation = np.median(np.abs(matrix - center), axis=0) * 1.4826
        raw_scale = np.where(iqr_scale > MIN_SCALE, iqr_scale, median_absolute_deviation)

    # Missing Price Action and user-profile observations are encoded as zero
    # with a matching zero validity mask. Fit their statistics only on rows
    # where the paired mask confirms that the value is available.
    for feature_index, mask_index in (validity_pairs or {}).items():
        valid_rows = matrix[:, mask_index] >= 0.5
        observed = matrix[valid_rows, feature_index]
        if observed.size == 0:
            center[feature_index] = 0.0
            raw_scale[feature_index] = 0.0
            continue

        if normalized_method == "standard":
            center[feature_index] = np.mean(observed, dtype=np.float64)
            raw_scale[feature_index] = np.std(observed, dtype=np.float64, ddof=0)
        else:
            observed_median = float(np.median(observed))
            q25 = float(np.percentile(observed, 25.0))
            q75 = float(np.percentile(observed, 75.0))
            iqr_scale = (q75 - q25) / 1.349
            mad_scale = float(np.median(np.abs(observed - observed_median))) * 1.4826
            center[feature_index] = observed_median
            raw_scale[feature_index] = iqr_scale if iqr_scale > MIN_SCALE else mad_scale

    constant_mask = raw_scale <= MIN_SCALE
    scale = np.where(constant_mask, 1.0, raw_scale)
    center = np.asarray(center, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)

    center[passthrough_mask] = 0.0
    scale[passthrough_mask] = 1.0
    constant_mask[passthrough_mask] = False

    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)):
        raise ScalingValidationError("Fitted scaler statistics contain non-finite values.")
    return center, scale, constant_mask



def fit_scaler(
    features: Any,
    *,
    feature_names: Optional[Sequence[str]] = None,
    method: str = DEFAULT_SCALING_METHOD,
    passthrough_mask: Optional[Sequence[bool]] = None,
    clip_value: Optional[float] = DEFAULT_CLIP_VALUE,
    dataset_id: Optional[str] = None,
    fit_indices: Optional[Sequence[int]] = None,
) -> FeatureScaler:
    """Fit a scaler from a feature matrix that must contain training rows only.

    For a complete dataset mapping, use ``fit_dataset_scaler`` instead. This
    matrix-level function cannot infer whether the caller supplied validation
    or test rows, so the caller is responsible for passing training rows only.
    """
    if isinstance(features, Mapping):
        if "features" in features and "splits" in features:
            return fit_dataset_scaler(
                features,
                method=method,
                clip_value=clip_value,
            )
        raise ScalingValidationError("Mapping input must be a complete dataset with features and splits.")

    matrix = _finite_matrix(features)
    names = _normalize_feature_names(feature_names, matrix.shape[1])
    if passthrough_mask is None:
        preserve = build_passthrough_mask(names) if names else np.zeros(matrix.shape[1], dtype=bool)
    else:
        preserve = np.asarray(passthrough_mask, dtype=bool).reshape(-1)
        if preserve.size != matrix.shape[1]:
            raise ScalingValidationError("Explicit passthrough mask does not match feature width.")

    validity_pairs = _validity_feature_pairs(names, matrix) if names else {}
    center, scale, constant_mask = _fit_statistics(
        matrix,
        method=method,
        passthrough_mask=preserve,
        validity_pairs=validity_pairs,
    )
    indices_hash = None
    if fit_indices is not None:
        index_values = [int(item) for item in fit_indices]
        indices_hash = hashlib.sha256(
            json.dumps(index_values, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    return FeatureScaler(
        mean=center,
        std=scale,
        feature_names=names,
        passthrough_mask=preserve,
        constant_mask=constant_mask,
        method=method,
        clip_value=clip_value,
        feature_schema_hash=_feature_schema_hash(names),
        fit_dataset_id=dataset_id,
        fit_sample_count=int(matrix.shape[0]),
        fit_indices_hash=indices_hash,
        fit_scope="CALLER_SUPPLIED_ROWS",
    )


def _normalize_split_indices(
    splits: Mapping[str, Any],
    split_name: str,
    sample_count: int,
) -> np.ndarray:
    raw_values = splits.get(split_name + "_indices", [])
    if isinstance(raw_values, (str, bytes)) or not isinstance(raw_values, (Sequence, np.ndarray)):
        raise ScalingValidationError(f"Dataset splits.{split_name}_indices must be a sequence.")

    indices: list[int] = []
    for raw_index in raw_values:
        if isinstance(raw_index, (bool, np.bool_)):
            raise ScalingValidationError(f"Dataset splits.{split_name}_indices contains a boolean index.")
        try:
            index = int(raw_index)
        except (TypeError, ValueError, OverflowError) as error:
            raise ScalingValidationError(
                f"Dataset splits.{split_name}_indices contains a non-integer index."
            ) from error
        if isinstance(raw_index, (float, np.floating)) and not float(raw_index).is_integer():
            raise ScalingValidationError(f"Dataset splits.{split_name}_indices contains a fractional index.")
        if index < 0 or index >= sample_count:
            raise ScalingValidationError(f"Dataset splits.{split_name}_indices contains an out-of-range index.")
        indices.append(index)

    if len(indices) != len(set(indices)):
        raise ScalingValidationError(f"Dataset splits.{split_name}_indices contains duplicate indices.")
    return np.asarray(indices, dtype=np.int64)


def _timestamp_value(value: Any) -> Optional[float]:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, np.datetime64):
        try:
            return float(value.astype("datetime64[ns]").astype(np.int64)) / 1_000_000_000.0
        except (TypeError, ValueError, OverflowError):
            return None
    if hasattr(value, "timestamp") and callable(getattr(value, "timestamp")):
        try:
            number = float(value.timestamp())
        except (TypeError, ValueError, OverflowError, OSError):
            return None
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except (TypeError, ValueError, OverflowError):
            try:
                from datetime import datetime, timezone
                normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
                parsed = datetime.fromisoformat(normalized)
                if parsed.tzinfo is None or parsed.utcoffset() is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                number = parsed.timestamp()
            except (TypeError, ValueError, OverflowError, OSError):
                return None
    else:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
    if not math.isfinite(number):
        return None
    if abs(number) >= 100_000_000_000:
        number /= 1000.0
    return number


def _validate_split_chronology(
    dataset: Mapping[str, Any],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    test_indices: np.ndarray,
    *,
    require_label_availability: bool = False,
) -> None:
    sample_metadata = dataset.get("sample_metadata")
    label_metadata = dataset.get("label_metadata")
    if not isinstance(sample_metadata, Sequence) or isinstance(sample_metadata, (str, bytes)):
        if require_label_availability:
            raise ScalingValidationError("Point-in-time dataset is missing sample_metadata.")
        return
    if not sample_metadata:
        if require_label_availability:
            raise ScalingValidationError("Point-in-time dataset has empty sample_metadata.")
        return

    metadata_count = len(sample_metadata)
    all_indices = np.concatenate((train_indices, validation_indices, test_indices))
    if all_indices.size and int(np.max(all_indices)) >= metadata_count:
        raise ScalingValidationError("Sample metadata does not cover the dataset split indices.")

    def decision_time(index: int) -> Optional[float]:
        item = sample_metadata[index]
        if not isinstance(item, Mapping):
            return None
        return _timestamp_value(item.get("decision_time"))

    split_values = {
        "train": train_indices,
        "validation": validation_indices,
        "test": test_indices,
    }
    split_times: Dict[str, list[float]] = {}
    for name, indices in split_values.items():
        times = [decision_time(int(index)) for index in indices]
        if times and any(value is None for value in times):
            raise ScalingValidationError(f"Sample metadata contains an invalid {name} decision_time.")
        resolved = [float(value) for value in times if value is not None]
        if resolved != sorted(resolved):
            raise ScalingValidationError(f"Dataset {name} rows are not chronological.")
        split_times[name] = resolved

    ordered_names = [name for name in ("train", "validation", "test") if split_times[name]]
    for previous, current in zip(ordered_names, ordered_names[1:]):
        if max(split_times[previous]) >= min(split_times[current]):
            raise ScalingValidationError(
                f"Dataset {previous} and {current} decisions are not chronologically separated."
            )

    if not isinstance(label_metadata, Sequence) or isinstance(label_metadata, (str, bytes)):
        if require_label_availability:
            raise ScalingValidationError("Point-in-time dataset is missing label_metadata.")
        return
    if len(label_metadata) != metadata_count:
        raise ScalingValidationError("Label metadata does not align with sample metadata.")

    next_train_boundary = (
        min(split_times["validation"])
        if split_times["validation"]
        else min(split_times["test"]) if split_times["test"] else None
    )
    boundaries = {
        "train": next_train_boundary,
        "validation": min(split_times["test"]) if split_times["test"] else None,
    }
    for split_name, boundary in boundaries.items():
        indices = split_values[split_name]
        if boundary is None or indices.size == 0:
            continue
        for index in indices:
            sample = sample_metadata[int(index)]
            label = label_metadata[int(index)]
            available_at = None
            if isinstance(sample, Mapping):
                available_at = _timestamp_value(sample.get("label_available_at"))
            if available_at is None and isinstance(label, Mapping):
                for key in ("outcome_known_at", "target_available_at", "label_available_at"):
                    available_at = _timestamp_value(label.get(key))
                    if available_at is not None:
                        break
            if available_at is None and require_label_availability:
                raise ScalingValidationError(
                    f"A {split_name} sample is missing label availability time required for leakage checks."
                )
            if available_at is not None and available_at >= boundary:
                raise ScalingValidationError(
                    f"A {split_name} label uses outcome information available at or after the next split boundary."
                )


def _training_indices(dataset: Mapping[str, Any], sample_count: int) -> np.ndarray:
    splits = dataset.get("splits")
    if not isinstance(splits, Mapping):
        raise ScalingValidationError("Dataset must contain chronological split metadata.")

    train = _normalize_split_indices(splits, "train", sample_count)
    validation = _normalize_split_indices(splits, "validation", sample_count)
    test = _normalize_split_indices(splits, "test", sample_count)

    all_indices = np.concatenate((train, validation, test))
    if all_indices.size != np.unique(all_indices).size:
        raise ScalingValidationError("Chronological train, validation and test splits overlap.")
    if train.size == 0:
        raise ScalingValidationError("Training split is empty; refusing to fit a scaler.")

    schema = dataset.get("feature_schema")
    schema_kind = str(schema.get("kind", "")).strip().upper() if isinstance(schema, Mapping) else ""
    _validate_split_chronology(
        dataset,
        train,
        validation,
        test,
        require_label_availability=schema_kind.endswith("_POINT_IN_TIME"),
    )
    return train


def _resolve_feature_schema(
    dataset: Mapping[str, Any],
    feature_names: Tuple[str, ...],
    feature_count: int,
) -> Dict[str, Any]:
    calculated_hash = _feature_schema_hash(feature_names)
    declared = dataset.get("feature_schema")
    declared = declared if isinstance(declared, Mapping) else {}

    declared_names = declared.get("feature_names")
    if declared_names is not None:
        normalized_declared = _normalize_feature_names(declared_names, feature_count)
        if normalized_declared != feature_names:
            raise ScalingValidationError("feature_schema.feature_names do not match the dataset feature order.")

    declared_count = declared.get("feature_count")
    if declared_count is not None:
        try:
            normalized_count = int(declared_count)
        except (TypeError, ValueError, OverflowError) as error:
            raise ScalingValidationError("feature_schema.feature_count must be an integer.") from error
        if normalized_count != feature_count:
            raise ScalingValidationError("feature_schema.feature_count does not match the feature matrix width.")

    declared_hashes = [
        value
        for value in (declared.get("sha256"), dataset.get("feature_schema_hash"))
        if value is not None
    ]
    for declared_hash in declared_hashes:
        if str(declared_hash).strip().lower() != calculated_hash:
            raise ScalingValidationError("Declared feature schema hash does not match the ordered feature names.")

    version = declared.get("version")
    if version is not None:
        try:
            version = int(version)
        except (TypeError, ValueError, OverflowError) as error:
            raise ScalingValidationError("feature_schema.version must be a positive integer.") from error
        if version <= 0:
            raise ScalingValidationError("feature_schema.version must be a positive integer.")

    kind = declared.get("kind")
    kind = str(kind).strip().upper() if kind is not None else None
    if kind == "":
        kind = None

    timeframe_order = declared.get("timeframe_order", ())
    if not isinstance(timeframe_order, Sequence) or isinstance(timeframe_order, (str, bytes)):
        raise ScalingValidationError("feature_schema.timeframe_order must be a sequence.")
    normalized_timeframes = tuple(str(item).strip().upper() for item in timeframe_order)
    if any(not item for item in normalized_timeframes) or len(set(normalized_timeframes)) != len(normalized_timeframes):
        raise ScalingValidationError("feature_schema.timeframe_order contains an empty or duplicate timeframe.")

    if kind and kind.endswith("_POINT_IN_TIME") and normalized_timeframes:
        observed_market_timeframes: list[str] = []
        observed_price_action_timeframes: list[str] = []
        for name in feature_names:
            parts = str(name).lower().split(".")
            if (
                len(parts) == 3
                and parts[0] == "market"
                and parts[2].startswith("feature_")
            ):
                timeframe = parts[1].upper()
                if timeframe not in observed_market_timeframes:
                    observed_market_timeframes.append(timeframe)
            elif len(parts) >= 3 and parts[0] == "price_action":
                timeframe = parts[1].upper()
                if timeframe not in observed_price_action_timeframes:
                    observed_price_action_timeframes.append(timeframe)

        if observed_market_timeframes and tuple(observed_market_timeframes) != normalized_timeframes:
            raise ScalingValidationError(
                "Market feature names do not follow the declared timeframe order."
            )
        if observed_price_action_timeframes and tuple(observed_price_action_timeframes) != normalized_timeframes:
            raise ScalingValidationError(
                "Price Action feature names do not follow the declared timeframe order."
            )
        if kind == "MARKET_PRICE_ACTION_USER_PROFILE_POINT_IN_TIME":
            if not observed_market_timeframes or not observed_price_action_timeframes:
                raise ScalingValidationError(
                    "The combined point-in-time schema must contain market and Price Action timeframe features."
                )

    return {
        "version": version,
        "kind": kind,
        "timeframe_order": normalized_timeframes,
        "sha256": calculated_hash,
    }


def fit_dataset_scaler(
    dataset: Mapping[str, Any],
    *,
    method: str = DEFAULT_SCALING_METHOD,
    clip_value: Optional[float] = DEFAULT_CLIP_VALUE,
) -> FeatureScaler:
    """Fit scaling statistics from chronological TRAIN rows only."""
    if not isinstance(dataset, Mapping):
        raise ScalingValidationError("dataset must be a mapping.")
    if "features" not in dataset:
        raise ScalingValidationError("Dataset is missing its features matrix.")

    matrix = _finite_matrix(dataset["features"])
    indices = _training_indices(dataset, matrix.shape[0])
    names = _normalize_feature_names(dataset.get("feature_names"), matrix.shape[1])
    if not names:
        raise ScalingValidationError("A trainable dataset must declare its ordered feature_names.")
    schema = _resolve_feature_schema(dataset, names, matrix.shape[1])

    scaler = fit_scaler(
        matrix[indices],
        feature_names=names,
        method=method,
        clip_value=clip_value,
        dataset_id=str(dataset.get("dataset_id")) if dataset.get("dataset_id") is not None else None,
        fit_indices=indices.tolist(),
    )
    scaler.feature_schema_hash = schema["sha256"]
    scaler.fit_scope = "TRAIN_SPLIT_ONLY"
    scaler.feature_schema_version = schema["version"]
    scaler.feature_schema_kind = schema["kind"]
    scaler.timeframe_order = schema["timeframe_order"]
    scaler.feature_dtype = "float32"
    return scaler


# ============================================================================
# APPLYING AND REVERSING SCALING
# ============================================================================

def _coerce_scaler(scaler: Any) -> FeatureScaler:
    if isinstance(scaler, FeatureScaler):
        return scaler
    if isinstance(scaler, Mapping):
        return FeatureScaler.from_dict(scaler)

    mean = getattr(scaler, "mean", None)
    std = getattr(scaler, "std", getattr(scaler, "scale", None))
    if mean is None or std is None:
        raise ScalingValidationError("scaler must expose mean and std/scale arrays.")
    return FeatureScaler(mean=mean, std=std)


def _check_feature_schema(
    scaler: FeatureScaler,
    feature_names: Optional[Sequence[str]],
    feature_count: int,
    feature_schema: Optional[Mapping[str, Any]] = None,
) -> None:
    if scaler.feature_count != feature_count:
        raise ScalingValidationError(
            f"Feature width {feature_count} does not match scaler width {scaler.feature_count}."
        )
    if feature_names is None:
        names = ()
    else:
        names = _normalize_feature_names(feature_names, feature_count)
    if names and scaler.feature_names and names != scaler.feature_names:
        raise ScalingValidationError("Feature names do not match the fitted scaler schema.")
    current_hash = _feature_schema_hash(names) if names else None
    if scaler.feature_schema_hash and current_hash and scaler.feature_schema_hash != current_hash:
        raise ScalingValidationError("Feature schema hash does not match the fitted scaler.")

    if feature_schema is not None:
        if not isinstance(feature_schema, Mapping):
            raise ScalingValidationError("feature_schema must be a mapping.")
        supplied_version = feature_schema.get("version")
        if supplied_version is not None and scaler.feature_schema_version is not None:
            try:
                normalized_version = int(supplied_version)
            except (TypeError, ValueError, OverflowError) as error:
                raise ScalingValidationError("Supplied feature schema version is invalid.") from error
            if normalized_version != scaler.feature_schema_version:
                raise ScalingValidationError("Feature schema version does not match the fitted scaler.")
        supplied_count = feature_schema.get("feature_count")
        if supplied_count is not None:
            try:
                normalized_count = int(supplied_count)
            except (TypeError, ValueError, OverflowError) as error:
                raise ScalingValidationError("Supplied feature schema feature_count is invalid.") from error
            if normalized_count != scaler.feature_count:
                raise ScalingValidationError("Feature schema feature_count does not match the fitted scaler.")
        supplied_hash = feature_schema.get("sha256")
        if supplied_hash is not None and scaler.feature_schema_hash is not None:
            if str(supplied_hash).strip().lower() != scaler.feature_schema_hash:
                raise ScalingValidationError("Feature schema hash does not match the fitted scaler.")
        supplied_names = feature_schema.get("feature_names")
        if supplied_names is not None and scaler.feature_names:
            normalized_names = _normalize_feature_names(supplied_names, scaler.feature_count)
            if normalized_names != scaler.feature_names:
                raise ScalingValidationError("Feature schema order does not match the fitted scaler.")
        supplied_kind = feature_schema.get("kind")
        if supplied_kind is not None and scaler.feature_schema_kind is not None:
            if str(supplied_kind).strip().upper() != scaler.feature_schema_kind.upper():
                raise ScalingValidationError("Feature schema kind does not match the fitted scaler.")
        supplied_timeframes = feature_schema.get("timeframe_order")
        if supplied_timeframes is not None and scaler.timeframe_order:
            if isinstance(supplied_timeframes, (str, bytes)) or not isinstance(supplied_timeframes, (Sequence, np.ndarray)):
                raise ScalingValidationError("Supplied feature timeframe order is invalid.")
            normalized = tuple(str(item).strip().upper() for item in supplied_timeframes)
            if normalized != scaler.timeframe_order:
                raise ScalingValidationError("Feature timeframe order does not match the fitted scaler.")


def apply_scaler(
    features: Any,
    scaler: Any,
    *,
    feature_names: Optional[Sequence[str]] = None,
    feature_schema: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Apply a previously fitted scaler without changing its stored statistics."""
    fitted = _coerce_scaler(scaler)
    matrix = _finite_matrix(features, allow_empty_rows=True)
    _check_feature_schema(fitted, feature_names, matrix.shape[1], feature_schema)

    transformed = (matrix - fitted.mean) / fitted.std
    preserve = fitted.passthrough_mask
    if fitted.clip_value is not None:
        continuous = ~preserve
        transformed[:, continuous] = np.clip(
            transformed[:, continuous],
            -float(fitted.clip_value),
            float(fitted.clip_value),
        )
    transformed[:, preserve] = matrix[:, preserve]

    # Preserve the historical behavior of previously serialized scalers.
    # Schema version 3 adds mask-aware normalization for the combined inputs.
    if fitted.schema_version >= SCALING_SCHEMA_VERSION:
        names_for_masks = (
            tuple(str(item) for item in feature_names)
            if feature_names is not None
            else fitted.feature_names
        )
        for feature_index, mask_index in _validity_feature_pairs(names_for_masks, matrix).items():
            invalid_rows = matrix[:, mask_index] < 0.5
            transformed[invalid_rows, feature_index] = 0.0

    if not np.all(np.isfinite(transformed)):
        raise ScalingValidationError("Scaled feature matrix contains NaN or infinity.")
    return transformed.astype(np.dtype(fitted.feature_dtype), copy=False)


def inverse_scaler(
    scaled_features: Any,
    scaler: Any,
    *,
    feature_names: Optional[Sequence[str]] = None,
    feature_schema: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Reverse standard or robust scaling for continuous feature columns."""
    fitted = _coerce_scaler(scaler)
    matrix = _finite_matrix(scaled_features, allow_empty_rows=True)
    _check_feature_schema(fitted, feature_names, matrix.shape[1], feature_schema)
    restored = matrix * fitted.std + fitted.mean
    preserve = fitted.passthrough_mask
    restored[:, preserve] = matrix[:, preserve]

    if fitted.schema_version >= SCALING_SCHEMA_VERSION:
        names_for_masks = (
            tuple(str(item) for item in feature_names)
            if feature_names is not None
            else fitted.feature_names
        )
        for feature_index, mask_index in _validity_feature_pairs(names_for_masks, matrix).items():
            invalid_rows = matrix[:, mask_index] < 0.5
            restored[invalid_rows, feature_index] = 0.0

    if not np.all(np.isfinite(restored)):
        raise ScalingValidationError("Inverse-scaled matrix contains NaN or infinity.")
    return restored.astype(np.dtype(fitted.feature_dtype), copy=False)


# ============================================================================
# DATASET TRANSFORMATION
# ============================================================================

def _dataset_feature_names(dataset: Mapping[str, Any]) -> Optional[Sequence[str]]:
    names = dataset.get("feature_names")
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        return names
    return None


def _transform_optional_matrix(
    dataset: Mapping[str, Any],
    source_key: str,
    target_key: str,
    scaler: FeatureScaler,
    feature_names: Optional[Sequence[str]],
    feature_schema: Optional[Mapping[str, Any]] = None,
) -> Optional[np.ndarray]:
    value = dataset.get(source_key)
    if value is None:
        return None
    matrix = _finite_matrix(value, allow_empty_rows=True)
    if matrix.shape[1] != scaler.feature_count:
        raise ScalingValidationError(
            f"{source_key} feature width does not match the fitted scaler."
        )
    return apply_scaler(
        matrix,
        scaler,
        feature_names=feature_names,
        feature_schema=feature_schema,
    )


def transform_dataset(
    dataset: Mapping[str, Any],
    scaler: Any,
    *,
    replace_features: bool = False,
    transform_candidates: bool = True,
    transform_all_setup_features: bool = True,
) -> Dict[str, Any]:
    """Return a dataset copy with scaled matrices and the raw data preserved.

    By default the original ``features`` matrix is retained and its transformed
    counterpart is stored in ``scaled_features``. Set ``replace_features`` to
    make ``features`` point to the scaled matrix while preserving the original
    matrix in ``raw_features``.
    """
    if not isinstance(dataset, Mapping):
        raise ScalingValidationError("dataset must be a mapping.")
    fitted = _coerce_scaler(scaler)
    result = dict(dataset)
    feature_names = _dataset_feature_names(dataset)
    raw_schema = dataset.get("feature_schema")
    feature_schema = raw_schema if isinstance(raw_schema, Mapping) else None

    raw_features = _finite_matrix(dataset.get("features"), allow_empty_rows=True)
    scaled_features = apply_scaler(
        raw_features,
        fitted,
        feature_names=feature_names,
        feature_schema=feature_schema,
    )
    result["scaled_features"] = scaled_features
    if replace_features:
        result["raw_features"] = raw_features.copy()
        result["features"] = scaled_features

    if transform_candidates:
        scaled_candidates = _transform_optional_matrix(
            dataset,
            "candidate_features",
            "scaled_candidate_features",
            fitted,
            feature_names,
            feature_schema,
        )
        if scaled_candidates is not None:
            result["scaled_candidate_features"] = scaled_candidates
            if replace_features:
                result["raw_candidate_features"] = np.asarray(
                    dataset.get("candidate_features"), dtype=np.float32
                ).copy()
                result["candidate_features"] = scaled_candidates

    if transform_all_setup_features:
        scaled_all = _transform_optional_matrix(
            dataset,
            "all_setup_features",
            "scaled_all_setup_features",
            fitted,
            feature_names,
            feature_schema,
        )
        if scaled_all is not None:
            result["scaled_all_setup_features"] = scaled_all
            if replace_features:
                result["raw_all_setup_features"] = np.asarray(
                    dataset.get("all_setup_features"), dtype=np.float32
                ).copy()
                result["all_setup_features"] = scaled_all

    scaled_all_samples = _transform_optional_matrix(
        dataset,
        "all_sample_features",
        "scaled_all_sample_features",
        fitted,
        feature_names,
        feature_schema,
    )
    if scaled_all_samples is not None:
        result["scaled_all_sample_features"] = scaled_all_samples
        if replace_features:
            result["raw_all_sample_features"] = np.asarray(
                dataset.get("all_sample_features"), dtype=np.float32
            ).copy()
            result["all_sample_features"] = scaled_all_samples

    result["scaling"] = {
        "schema_version": SCALING_SCHEMA_VERSION,
        "status": "FITTED",
        "method": fitted.method,
        "fit_scope": fitted.fit_scope,
        "fit_sample_count": fitted.fit_sample_count,
        "fit_dataset_id": fitted.fit_dataset_id,
        "fit_indices_hash": fitted.fit_indices_hash,
        "feature_count": fitted.feature_count,
        "feature_schema_hash": fitted.feature_schema_hash,
        "feature_schema_version": fitted.feature_schema_version,
        "feature_schema_kind": fitted.feature_schema_kind,
        "timeframe_order": list(fitted.timeframe_order),
        "feature_dtype": fitted.feature_dtype,
        "clip_value": fitted.clip_value,
    }
    result["scaler"] = fitted.to_dict()
    return result


def fit_transform_dataset(
    dataset: Mapping[str, Any],
    *,
    method: str = DEFAULT_SCALING_METHOD,
    clip_value: Optional[float] = DEFAULT_CLIP_VALUE,
    replace_features: bool = False,
) -> Tuple[Dict[str, Any], FeatureScaler]:
    """Fit from train indices and transform all dataset feature matrices."""
    scaler = fit_dataset_scaler(dataset, method=method, clip_value=clip_value)
    transformed = transform_dataset(
        dataset,
        scaler,
        replace_features=replace_features,
    )
    return transformed, scaler


def transform_splits(
    dataset: Mapping[str, Any],
    scaler: Any,
) -> Dict[str, np.ndarray]:
    """Return independently indexed train, validation and test feature matrices."""
    if not isinstance(dataset, Mapping):
        raise ScalingValidationError("dataset must be a mapping.")
    fitted = _coerce_scaler(scaler)
    matrix = _finite_matrix(dataset.get("features"), allow_empty_rows=True)
    names = _dataset_feature_names(dataset)
    schema = dataset.get("feature_schema")
    schema = schema if isinstance(schema, Mapping) else None
    scaled = apply_scaler(matrix, fitted, feature_names=names, feature_schema=schema)
    splits = dataset.get("splits", {})
    if not isinstance(splits, Mapping):
        raise ScalingValidationError("dataset.splits must be a mapping.")

    train_indices = _normalize_split_indices(splits, "train", matrix.shape[0])
    validation_indices = _normalize_split_indices(splits, "validation", matrix.shape[0])
    test_indices = _normalize_split_indices(splits, "test", matrix.shape[0])
    combined = np.concatenate((train_indices, validation_indices, test_indices))
    if combined.size != np.unique(combined).size:
        raise ScalingValidationError("Chronological split indices overlap.")
    schema_kind = str(schema.get("kind", "")).strip().upper() if isinstance(schema, Mapping) else ""
    _validate_split_chronology(
        dataset,
        train_indices,
        validation_indices,
        test_indices,
        require_label_availability=schema_kind.endswith("_POINT_IN_TIME"),
    )

    return {
        "train": scaled[train_indices],
        "validation": scaled[validation_indices],
        "test": scaled[test_indices],
    }


# ============================================================================
# VALIDATION AND SERIALIZATION
# ============================================================================

def validate_scaler(scaler: Any) -> Dict[str, Any]:
    """Validate a scaler object or serialized mapping."""
    errors = []
    warnings = []
    try:
        fitted = _coerce_scaler(scaler)
    except (ScalingError, TypeError, ValueError) as error:
        return {"valid": False, "errors": [str(error)], "warnings": []}

    if fitted.fit_sample_count <= 0:
        warnings.append("Scaler does not record a positive fitting sample count.")
    if fitted.fit_scope != "TRAIN_SPLIT_ONLY":
        warnings.append("Scaler was not proven to be fitted exclusively on the training split.")
    if not fitted.feature_schema_hash:
        warnings.append("Scaler has no feature schema hash.")
    if fitted.schema_version < SCALING_SCHEMA_VERSION:
        warnings.append("Scaler uses a legacy serialization schema.")
    if fitted.feature_schema_version is None:
        warnings.append("Scaler does not record the source feature schema version.")
    if not fitted.feature_names:
        warnings.append("Scaler has no feature names; only feature width can be checked.")
    if np.any(fitted.constant_mask):
        warnings.append(
            f"{int(np.sum(fitted.constant_mask))} constant feature(s) were assigned unit scale."
        )
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "feature_count": fitted.feature_count,
        "fit_sample_count": fitted.fit_sample_count,
        "fit_scope": fitted.fit_scope,
        "method": fitted.method,
        "feature_schema_hash": fitted.feature_schema_hash,
    }


def scaler_to_serializable(scaler: Any) -> Dict[str, Any]:
    """Convert a scaler to a JSON-compatible dictionary."""
    return _coerce_scaler(scaler).to_dict()


def scaler_from_serializable(value: Mapping[str, Any]) -> FeatureScaler:
    """Restore a scaler from a JSON-compatible dictionary."""
    return FeatureScaler.from_dict(value)


def scaler_from_checkpoint(
    checkpoint: Mapping[str, Any],
) -> FeatureScaler:
    """Restore and validate the scaler embedded in a model checkpoint."""

    if not isinstance(checkpoint, Mapping):
        raise ScalingValidationError(
            "Model checkpoint must be a mapping."
        )

    payload = checkpoint.get("scaler")

    if not isinstance(payload, Mapping):
        raise ScalingValidationError(
            "Model checkpoint does not contain an embedded scaler."
        )

    scaler = scaler_from_serializable(payload)

    # Verify duplicated statistics stored at checkpoint level.
    for checkpoint_key, scaler_values in (
        ("feature_mean", scaler.mean),
        ("feature_std", scaler.std),
    ):
        stored_values = checkpoint.get(checkpoint_key)

        if stored_values is None:
            continue

        try:
            stored_array = np.asarray(
                stored_values,
                dtype=np.float64,
            ).reshape(-1)
        except (TypeError, ValueError, OverflowError) as error:
            raise ScalingValidationError(
                f"Invalid checkpoint scaler field: {checkpoint_key}."
            ) from error

        if (
            stored_array.shape != scaler_values.shape
            or not np.all(np.isfinite(stored_array))
            or not np.array_equal(
                stored_array,
                scaler_values,
            )
        ):
            raise ScalingValidationError(
                f"Embedded scaler does not match {checkpoint_key}."
            )

    checkpoint_schema_hash = checkpoint.get("feature_schema_hash")
    if checkpoint_schema_hash is not None and scaler.feature_schema_hash is not None:
        if str(checkpoint_schema_hash) != scaler.feature_schema_hash:
            raise ScalingValidationError("Embedded scaler does not match checkpoint feature_schema_hash.")

    checkpoint_feature_names = checkpoint.get("feature_names")
    if checkpoint_feature_names is not None and scaler.feature_names:
        if tuple(str(item) for item in checkpoint_feature_names) != scaler.feature_names:
            raise ScalingValidationError("Embedded scaler feature order does not match checkpoint feature_names.")

    checkpoint_feature_count = checkpoint.get("input_size")
    if checkpoint_feature_count is not None:
        try:
            normalized_count = int(checkpoint_feature_count)
        except (TypeError, ValueError, OverflowError) as error:
            raise ScalingValidationError("Checkpoint input_size is invalid.") from error
        if normalized_count != scaler.feature_count:
            raise ScalingValidationError("Embedded scaler width does not match checkpoint input_size.")

    checkpoint_schema_version = checkpoint.get("feature_schema_version")
    if checkpoint_schema_version is not None and scaler.feature_schema_version is not None:
        try:
            normalized_version = int(checkpoint_schema_version)
        except (TypeError, ValueError, OverflowError) as error:
            raise ScalingValidationError("Checkpoint feature_schema_version is invalid.") from error
        if normalized_version != scaler.feature_schema_version:
            raise ScalingValidationError("Embedded scaler feature schema version does not match checkpoint.")

    checkpoint_schema_kind = checkpoint.get("feature_schema_kind")
    if checkpoint_schema_kind is not None and scaler.feature_schema_kind is not None:
        if str(checkpoint_schema_kind) != scaler.feature_schema_kind:
            raise ScalingValidationError("Embedded scaler feature schema kind does not match checkpoint.")

    checkpoint_timeframes = checkpoint.get("timeframe_order")
    if checkpoint_timeframes is not None and scaler.timeframe_order:
        if isinstance(checkpoint_timeframes, (str, bytes)) or not isinstance(checkpoint_timeframes, (Sequence, np.ndarray)):
            raise ScalingValidationError("Checkpoint timeframe_order is invalid.")
        if tuple(str(item).strip().upper() for item in checkpoint_timeframes) != scaler.timeframe_order:
            raise ScalingValidationError("Embedded scaler timeframe order does not match checkpoint.")

    return scaler


def dataset_scaling_report(dataset: Mapping[str, Any], scaler: Any) -> Dict[str, Any]:
    """Summarize the dataset/scaler compatibility and train-only fitting scope."""
    fitted = _coerce_scaler(scaler)
    matrix = _finite_matrix(dataset.get("features"), allow_empty_rows=True)
    names = _dataset_feature_names(dataset)
    feature_schema = dataset.get("feature_schema")
    _check_feature_schema(
        fitted,
        names,
        matrix.shape[1],
        feature_schema if isinstance(feature_schema, Mapping) else None,
    )
    train_indices = _training_indices(dataset, matrix.shape[0])
    splits = dataset.get("splits", {})
    validation_count = len(splits.get("validation_indices", [])) if isinstance(splits, Mapping) else 0
    test_count = len(splits.get("test_indices", [])) if isinstance(splits, Mapping) else 0
    expected_indices_hash = hashlib.sha256(
        json.dumps(train_indices.tolist(), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if fitted.fit_scope == "TRAIN_SPLIT_ONLY":
        if fitted.fit_sample_count != int(train_indices.size):
            raise ScalingValidationError("Scaler fit sample count does not match the current TRAIN split.")
        if fitted.fit_indices_hash and fitted.fit_indices_hash != expected_indices_hash:
            raise ScalingValidationError("Scaler fit indices do not match the current TRAIN split.")
        dataset_id = dataset.get("dataset_id")
        if fitted.fit_dataset_id and dataset_id is not None and str(fitted.fit_dataset_id) != str(dataset_id):
            raise ScalingValidationError("Scaler was fitted on a different dataset_id.")
    return {
        "valid": True,
        "dataset_id": dataset.get("dataset_id"),
        "fit_dataset_id": fitted.fit_dataset_id,
        "feature_schema_hash": fitted.feature_schema_hash,
        "feature_count": fitted.feature_count,
        "train_count": int(train_indices.size),
        "validation_count": validation_count,
        "test_count": test_count,
        "fit_sample_count": fitted.fit_sample_count,
        "fit_scope": fitted.fit_scope,
        "fit_indices_hash": fitted.fit_indices_hash,
        "feature_schema_version": fitted.feature_schema_version,
        "feature_schema_kind": fitted.feature_schema_kind,
        "timeframe_order": list(fitted.timeframe_order),
        "feature_dtype": fitted.feature_dtype,
        "method": fitted.method,
    }


# ============================================================================
# PUBLIC EXPORTS
# ============================================================================

__all__ = [
    "SCALING_SCHEMA_VERSION",
    "LEGACY_SCALING_SCHEMA_VERSION",
    "DEFAULT_SCALING_METHOD",
    "SUPPORTED_SCALING_METHODS",
    "DEFAULT_CLIP_VALUE",
    "ScalingError",
    "ScalingValidationError",
    "FeatureScaler",
    "build_passthrough_mask",
    "fit_scaler",
    "fit_dataset_scaler",
    "apply_scaler",
    "inverse_scaler",
    "transform_dataset",
    "fit_transform_dataset",
    "transform_splits",
    "validate_scaler",
    "scaler_to_serializable",
    "scaler_from_serializable",
    "scaler_from_checkpoint",
    "dataset_scaling_report",
]
