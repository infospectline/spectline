"""Build point-in-time-safe labels for Spectline trade records and autonomous decisions."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    from .settings import OUTCOME_SL_FIRST, OUTCOME_TP_FIRST, DIRECTION_TO_INDEX
except ImportError:
    try:
        from engine.settings import OUTCOME_SL_FIRST, OUTCOME_TP_FIRST, DIRECTION_TO_INDEX
    except ImportError:
        OUTCOME_SL_FIRST = 0
        OUTCOME_TP_FIRST = 1
        DIRECTION_TO_INDEX = {"WAIT": 0, "LONG": 1, "SHORT": 2}


# ============================================================================
# LEGACY BINARY LABEL CONFIGURATION
# ============================================================================

LABEL_SCHEMA_VERSION = 2
LABEL_TARGET_NAME = "TP_BEFORE_SL"
LABEL_VALUE_FIELD = "actual_outcome"
LABEL_AVAILABLE_TIME_FIELD = "end_time"
ENTRY_TIME_FIELDS = ("entry_time", "entry_candle_time", "opened_at")
END_TIME_FIELDS = ("end_time", "exit_time", "closed_at")
PREDICTION_TIME_FIELDS = ("predicted_at", "prediction_time", "prediction_timestamp")
PREDICTION_PROBABILITY_FIELDS = (
    "predicted_probability_at_entry",
    "tp_before_sl_probability",
)
IDENTITY_FIELDS = ("user_id", "market", "strategy_id", "tradingbot_id")
_PATTERN_ID_PATTERN = re.compile(r"^\d{4}$")

OUTCOME_NAMES = {
    OUTCOME_SL_FIRST: "SL",
    OUTCOME_TP_FIRST: "TP",
}

OUTCOME_ALIASES = {
    "0": "SL",
    "SL": "SL",
    "SL_FIRST": "SL",
    "SL_BEFORE_TP": "SL",
    "STOP_LOSS_FIRST": "SL",
    "LOSS": "SL",
    "LOSING": "SL",
    "1": "TP",
    "TP": "TP",
    "TP_FIRST": "TP",
    "TP_BEFORE_SL": "TP",
    "TAKE_PROFIT_FIRST": "TP",
    "WIN": "TP",
    "WON": "TP",
    "AMBIGUOUS": "AMBIGUOUS",
    "UNRESOLVED": "AMBIGUOUS",
    "UNKNOWN_ORDER": "AMBIGUOUS",
    "SL_TP_ORDER_UNRESOLVED": "AMBIGUOUS",
}


# ============================================================================
# AUTONOMOUS MULTI-OUTPUT LABEL CONFIGURATION
# ============================================================================

AUTONOMOUS_LABEL_SCHEMA_VERSION = 1
AUTONOMOUS_TARGET_SCHEMA = "AUTONOMOUS_ACTION_ENTRY_SL_TP_V1"
AUTONOMOUS_ACTION_TARGET_NAME = "ACTION_WAIT_BUY_SELL"
AUTONOMOUS_PRICE_TARGET_FIELDS = (
    "entry_target",
    "stop_loss_target",
    "take_profit_target",
)
AUTONOMOUS_ACTION_CLASSES = ("WAIT", "BUY", "SELL")

# Keep the action indexes aligned with engine.features.setup_target_vector.
AUTONOMOUS_ACTION_TO_INDEX = {
    "WAIT": int(DIRECTION_TO_INDEX.get("WAIT", 0)),
    "BUY": int(DIRECTION_TO_INDEX.get("LONG", 1)),
    "SELL": int(DIRECTION_TO_INDEX.get("SHORT", 2)),
}
AUTONOMOUS_INDEX_TO_ACTION = {
    index: action for action, index in AUTONOMOUS_ACTION_TO_INDEX.items()
}
AUTONOMOUS_OUTCOME_TO_INDEX = {
    "SL": int(OUTCOME_SL_FIRST),
    "TP": int(OUTCOME_TP_FIRST),
}
DEFAULT_WAIT_SAMPLE_WEIGHT = 0.25
DEFAULT_WAIT_EXCLUSION_SECONDS = 1800


# ============================================================================
# ERRORS AND DATA TYPES
# ============================================================================

class LabelError(RuntimeError):
    """Base exception for trade-label processing errors."""


class LabelValidationError(LabelError, ValueError):
    """Raised when a record violates the supervised-label contract."""


@dataclass(frozen=True)
class LabelBuildResult:
    id: Optional[int]
    status: str
    label: Optional[Dict[str, Any]] = None
    reason: Optional[str] = None
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def eligible(self) -> bool:
        return self.label is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "label": dict(self.label) if self.label is not None else None,
            "reason": self.reason,
            "warnings": list(self.warnings),
        }


# ============================================================================
# VALUE AND TIME NORMALIZATION
# ============================================================================

def _first_value(record: Mapping[str, Any], field_names: Sequence[str]) -> Any:
    for field_name in field_names:
        value = record.get(field_name)
        if value is not None and value != "":
            return value
    return None


def parse_timestamp(value: Any) -> Optional[int]:
    """Convert a supported timestamp representation to UTC epoch seconds."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return None
        return int(numeric)

    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            numeric = float(text)
        except (TypeError, ValueError, OverflowError):
            numeric = None
        if numeric is not None:
            if not math.isfinite(numeric):
                return None
            return int(numeric)
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.astimezone(timezone.utc).timestamp())


def _finite_positive_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(numeric) or numeric <= 0.0:
        return None
    return numeric


def normalize_probability(value: Any) -> Optional[float]:
    """Normalize a probability expressed as a fraction or percentage."""
    if value is None or isinstance(value, bool):
        return None
    try:
        probability = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(probability):
        return None
    if 1.0 < probability <= 100.0:
        probability /= 100.0
    if not 0.0 <= probability <= 1.0:
        return None
    return float(probability)


def normalize_outcome(value: Any) -> Optional[str]:
    """Normalize TP/SL outcomes while retaining ambiguous states."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return None
        if numeric == OUTCOME_SL_FIRST:
            return "SL"
        if numeric == OUTCOME_TP_FIRST:
            return "TP"
        return None

    text = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    return OUTCOME_ALIASES.get(text)


def normalize_action(value: Any) -> Optional[str]:
    """Normalize action aliases to WAIT, BUY or SELL."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "WAIT": "WAIT",
        "NONE": "WAIT",
        "NO_TRADE": "WAIT",
        "NO_TRADE_CANDIDATE": "WAIT",
        "BUY": "BUY",
        "LONG": "BUY",
        "SELL": "SELL",
        "SHORT": "SELL",
    }
    return aliases.get(text)


def normalize_status(record: Mapping[str, Any]) -> str:
    raw_outcome = record.get("actual_outcome", record.get("result"))
    actual_outcome = normalize_outcome(raw_outcome)
    end_time = parse_timestamp(_first_value(record, END_TIME_FIELDS))

    if actual_outcome == "AMBIGUOUS":
        return "AMBIGUOUS"
    if actual_outcome in ("TP", "SL"):
        return "CLOSED_LABELLED" if end_time is not None else "CLOSED_UNLABELLED"
    if raw_outcome is not None and str(raw_outcome).strip().upper() not in {
        "", "NULL", "NONE", "UNLABELLED", "UNLABELED", "OPEN"
    }:
        return "INVALID"
    return "OPEN" if end_time is None else "CLOSED_UNLABELLED"


def _identity_values(
    record: Mapping[str, Any],
    inherited_identity: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Optional[str]]:
    nested = record.get("identity")
    nested_identity = nested if isinstance(nested, Mapping) else {}
    inherited = inherited_identity if isinstance(inherited_identity, Mapping) else {}
    result: Dict[str, Optional[str]] = {}

    for field_name in IDENTITY_FIELDS:
        supplied_values = []
        for value in (
            record.get(field_name),
            nested_identity.get(field_name),
            inherited.get(field_name),
        ):
            if value is None or not str(value).strip():
                continue
            normalized = str(value).strip().upper() if field_name == "market" else str(value).strip()
            supplied_values.append(normalized)

        if supplied_values and any(value != supplied_values[0] for value in supplied_values[1:]):
            raise LabelValidationError(
                f"Trade {field_name} does not match the supplied customer identity."
            )

        value = _first_value(
            record,
            (field_name,),
        )
        if value is None:
            value = nested_identity.get(field_name)
        if value is None:
            value = inherited.get(field_name)

        if value is None or not str(value).strip():
            result[field_name] = None
        elif field_name == "market":
            result[field_name] = str(value).strip().upper()
        else:
            result[field_name] = str(value).strip()

    present = [value is not None for value in result.values()]
    if any(present) and not all(present):
        missing = [name for name, value in result.items() if value is None]
        raise LabelValidationError(
            "Trade identity is incomplete; missing " + ", ".join(missing) + "."
        )
    return result


def _normalize_complete_identity(identity: Any) -> Dict[str, str]:
    if not isinstance(identity, Mapping):
        raise LabelValidationError("A complete customer identity mapping is required.")
    values = _identity_values(identity, None)
    missing = [name for name in IDENTITY_FIELDS if not values.get(name)]
    if missing:
        raise LabelValidationError(
            "Customer identity is incomplete; missing " + ", ".join(missing) + "."
        )
    return {name: str(values[name]) for name in IDENTITY_FIELDS}


def _setup_identifier(record: Mapping[str, Any]) -> Optional[int]:
    value = record.get("id", record.get("setup_id"))
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        identifier = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        identifier = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        identifier = int(value.strip())
    else:
        return None
    return identifier if identifier > 0 else None


def _pattern_ids(record: Mapping[str, Any]) -> List[str]:
    supplied: List[Any] = []
    raw_ids = record.get("linked_pattern_ids", [])
    if isinstance(raw_ids, Sequence) and not isinstance(raw_ids, (str, bytes)):
        supplied.extend(raw_ids)
    for field_name in ("pattern_id", "associated_pattern_id"):
        if record.get(field_name) is not None:
            supplied.append(record[field_name])

    normalized: List[str] = []
    for raw_value in supplied:
        value = str(raw_value).strip()
        if value.isdigit() and len(value) < 4:
            value = value.zfill(4)
        if _PATTERN_ID_PATTERN.fullmatch(value) and value not in normalized:
            normalized.append(value)
    return normalized


def _stable_label_id(identity: Mapping[str, Optional[str]], setup_id: int) -> str:
    identity_key = "|".join(str(identity.get(name) or "") for name in IDENTITY_FIELDS)
    return f"{identity_key}|{int(setup_id)}"


# ============================================================================
# LEGACY BINARY LABEL CONSTRUCTION
# ============================================================================

def classify_trade_record(record: Mapping[str, Any]) -> LabelBuildResult:
    """Classify one legacy trade record without constructing a target."""
    if not isinstance(record, Mapping):
        return LabelBuildResult(None, "INVALID", reason="Trade record must be a mapping.")

    setup_id = _setup_identifier(record)
    if setup_id is None:
        return LabelBuildResult(None, "INVALID", reason="A positive setup id is required.")

    status = normalize_status(record)
    if status == "INVALID":
        return LabelBuildResult(setup_id, "INVALID", reason="Trade outcome is invalid.")
    if status == "AMBIGUOUS":
        return LabelBuildResult(setup_id, "AMBIGUOUS", reason="TP/SL execution order is ambiguous.")
    if status == "OPEN":
        return LabelBuildResult(setup_id, "OPEN", reason="Open trades cannot receive a final outcome label.")
    if status == "CLOSED_UNLABELLED":
        return LabelBuildResult(setup_id, "CLOSED_UNLABELLED", reason="Closed trade has no valid TP/SL outcome.")

    entry_time = parse_timestamp(_first_value(record, ENTRY_TIME_FIELDS))
    end_time = parse_timestamp(_first_value(record, END_TIME_FIELDS))
    if entry_time is None or end_time is None:
        return LabelBuildResult(
            setup_id,
            "CLOSED_UNLABELLED",
            reason="A valid entry_time and end_time are required.",
        )
    if end_time < entry_time:
        return LabelBuildResult(setup_id, "INVALID", reason="end_time cannot precede entry_time.")

    return LabelBuildResult(setup_id, "CLOSED_LABELLED")


def build_trade_label(
    record: Mapping[str, Any],
    *,
    identity: Optional[Mapping[str, Any]] = None,
    label_source: Optional[str] = None,
) -> LabelBuildResult:
    """Build one legacy TP-before-SL label without labelling open trades."""
    classification = classify_trade_record(record)
    if classification.status != "CLOSED_LABELLED":
        return classification

    setup_id = classification.id
    actual_outcome = normalize_outcome(record.get("actual_outcome", record.get("result")))
    entry_time = parse_timestamp(_first_value(record, ENTRY_TIME_FIELDS))
    end_time = parse_timestamp(_first_value(record, END_TIME_FIELDS))
    if setup_id is None or actual_outcome not in ("TP", "SL") or entry_time is None or end_time is None:
        return LabelBuildResult(
            setup_id,
            "CLOSED_UNLABELLED",
            reason="A valid setup id, TP/SL outcome and entry/end timestamps are required.",
        )

    try:
        identity_values = _identity_values(record, identity)
    except LabelValidationError as error:
        return LabelBuildResult(setup_id, "INVALID", reason=str(error))

    numeric_label = OUTCOME_TP_FIRST if actual_outcome == "TP" else OUTCOME_SL_FIRST
    source_value = label_source or record.get("label_source") or "SETUPS_JSON"
    label: Dict[str, Any] = {
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "label_id": _stable_label_id(identity_values, setup_id),
        "id": setup_id,
        "label_target": LABEL_TARGET_NAME,
        **identity_values,
        "entry_time": entry_time,
        "end_time": end_time,
        "outcome_known_at": end_time,
        "actual_outcome": actual_outcome,
        "label": int(numeric_label),
        "outcome_name": actual_outcome,
        "label_source": str(source_value).strip().upper() or "SETUPS_JSON",
        "linked_pattern_ids": _pattern_ids(record),
    }

    for field_name in ("timeframe", "entry_timeframe", "model_timeframe", "strategy_name"):
        value = record.get(field_name)
        if value is not None:
            label[field_name] = (
                str(value).strip().upper()
                if "timeframe" in field_name
                else str(value).strip()
            )

    for field_name in ("model_version", "catalog_version", "dataset_version"):
        value = record.get(field_name)
        if value is not None:
            label[field_name] = str(value).strip()

    prediction_probability = normalize_probability(
        _first_value(record, PREDICTION_PROBABILITY_FIELDS)
    )
    prediction_time = parse_timestamp(_first_value(record, PREDICTION_TIME_FIELDS))
    warnings: List[str] = []
    if prediction_probability is not None and prediction_time is not None:
        if prediction_time <= entry_time:
            label["prediction_context"] = {
                "predicted_probability_at_entry": prediction_probability,
                "predicted_at": prediction_time,
                "target": LABEL_TARGET_NAME,
            }
        else:
            warnings.append("Prediction timestamp is later than entry_time and was excluded.")
    elif any(record.get(name) is not None for name in PREDICTION_PROBABILITY_FIELDS):
        warnings.append("Prediction metadata was incomplete or invalid and was excluded.")

    for field_name in ("setup_quality_probability", "model_probabilities"):
        if record.get(field_name) is not None:
            label.setdefault("non_target_model_metadata", {})[field_name] = record[field_name]

    validation = validate_label_record(label)
    if validation["errors"]:
        return LabelBuildResult(
            setup_id,
            "INVALID",
            reason="; ".join(validation["errors"]),
            warnings=tuple(warnings),
        )

    return LabelBuildResult(setup_id, "LABELLED", label=label, warnings=tuple(warnings))


def validate_label_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate the legacy binary label schema."""
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(record, Mapping):
        return {"valid": False, "errors": ["Label record must be a mapping."], "warnings": []}

    identifier = record.get("id")
    if isinstance(identifier, bool) or not isinstance(identifier, int) or identifier <= 0:
        errors.append("id must be a positive integer.")

    actual_outcome = normalize_outcome(record.get("actual_outcome"))
    if actual_outcome not in ("TP", "SL"):
        errors.append("actual_outcome must be TP or SL.")

    label_value = record.get("label")
    if (
        isinstance(label_value, bool)
        or not isinstance(label_value, int)
        or label_value not in (OUTCOME_SL_FIRST, OUTCOME_TP_FIRST)
    ):
        errors.append("label must be integer 0 or 1.")
    elif actual_outcome in ("TP", "SL"):
        expected = OUTCOME_TP_FIRST if actual_outcome == "TP" else OUTCOME_SL_FIRST
        if label_value != expected:
            errors.append("label does not match actual_outcome.")

    for field_name in ("label_target", "label_source"):
        if not isinstance(record.get(field_name), str) or not record[field_name].strip():
            errors.append(f"{field_name} must be a non-empty string.")

    entry_time = parse_timestamp(record.get("entry_time"))
    end_time = parse_timestamp(record.get("end_time"))
    if entry_time is None:
        errors.append("entry_time is missing or invalid.")
    if end_time is None:
        errors.append("end_time is missing or invalid.")
    if entry_time is not None and end_time is not None and end_time < entry_time:
        errors.append("end_time cannot precede entry_time.")

    identity_values = [record.get(name) for name in IDENTITY_FIELDS]
    identity_presence = [value is not None and bool(str(value).strip()) for value in identity_values]
    if any(identity_presence) and not all(identity_presence):
        errors.append("Customer identity must contain all four identity fields or none.")

    pattern_ids = record.get("linked_pattern_ids")
    if pattern_ids is not None:
        if not isinstance(pattern_ids, Sequence) or isinstance(pattern_ids, (str, bytes)):
            errors.append("linked_pattern_ids must be a sequence.")
        else:
            for pattern_id in pattern_ids:
                if not isinstance(pattern_id, str) or not _PATTERN_ID_PATTERN.fullmatch(pattern_id):
                    errors.append("Every linked pattern ID must contain exactly four digits.")
                    break

    prediction_context = record.get("prediction_context")
    if prediction_context is not None:
        if not isinstance(prediction_context, Mapping):
            errors.append("prediction_context must be a mapping.")
        else:
            probability = normalize_probability(prediction_context.get("predicted_probability_at_entry"))
            predicted_at = parse_timestamp(prediction_context.get("predicted_at"))
            if probability is None:
                warnings.append("prediction_context probability is invalid.")
            if predicted_at is None:
                warnings.append("prediction_context predicted_at is invalid.")
            elif entry_time is not None and predicted_at > entry_time:
                warnings.append("prediction_context was not available at entry_time.")

    return {"valid": not errors, "errors": errors, "warnings": warnings}


# ============================================================================
# LEGACY LABEL COLLECTION HELPERS
# ============================================================================

def _record_key(
    record: Mapping[str, Any],
    inherited_identity: Optional[Mapping[str, Any]],
) -> Tuple[str, str]:
    setup_id = _setup_identifier(record)
    identifier_key = str(setup_id) if setup_id is not None else ""
    try:
        identity_values = _identity_values(record, inherited_identity)
    except LabelValidationError:
        identity_values = {name: None for name in IDENTITY_FIELDS}
    identity_key = "|".join(str(identity_values[name] or "") for name in IDENTITY_FIELDS)
    return identity_key, identifier_key


def _merge_prediction_metadata(
    record: Mapping[str, Any],
    predictions_by_key: Mapping[Tuple[str, str], Mapping[str, Any]],
    inherited_identity: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    merged = dict(record)
    prediction = predictions_by_key.get(_record_key(record, inherited_identity))
    if prediction is None:
        return merged
    if merged.get("predicted_probability_at_entry") is None:
        merged["predicted_probability_at_entry"] = prediction.get("predicted_probability_at_entry")
    if merged.get("predicted_at") is None:
        merged["predicted_at"] = prediction.get("predicted_at")
    return merged


def build_trade_labels(
    trades: Iterable[Mapping[str, Any]],
    *,
    identity: Optional[Mapping[str, Any]] = None,
    label_source: Optional[str] = None,
    include_report: bool = False,
) -> Any:
    labels: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    seen: Dict[Tuple[str, str], Dict[str, Any]] = {}
    duplicate_count = 0
    conflict_count = 0
    input_count = 0

    for index, trade in enumerate(trades):
        input_count += 1
        if not isinstance(trade, Mapping):
            excluded.append({"index": index, "status": "INVALID", "reason": "Trade record must be a mapping."})
            continue

        result = build_trade_label(trade, identity=identity, label_source=label_source)
        if result.label is None:
            excluded.append({"id": result.id, "status": result.status, "reason": result.reason})
            continue

        key = _record_key(result.label, identity)
        previous = seen.get(key)
        if previous is not None:
            duplicate_count += 1
            if (
                previous.get("actual_outcome") != result.label.get("actual_outcome")
                or previous.get("entry_time") != result.label.get("entry_time")
                or previous.get("end_time") != result.label.get("end_time")
            ):
                conflict_count += 1
                excluded.append({
                    "id": result.id,
                    "status": "CONFLICT",
                    "reason": "A duplicate setup id contains conflicting label data.",
                })
            continue

        seen[key] = dict(result.label)
        labels.append(dict(result.label))

    labels.sort(key=lambda item: (int(item["end_time"]), int(item["entry_time"]), int(item["id"])))
    if not include_report:
        return labels

    return {
        "labels": labels,
        "report": {
            "input_trade_count": input_count,
            "label_count": len(labels),
            "excluded_count": len(excluded),
            "duplicate_count": duplicate_count,
            "conflict_count": conflict_count,
            "excluded": excluded,
            "target": LABEL_TARGET_NAME,
            "label_mapping": {"SL": OUTCOME_SL_FIRST, "TP": OUTCOME_TP_FIRST},
        },
    }


def build_labels_from_bundle(
    data_bundle: Mapping[str, Any],
    *,
    include_report: bool = False,
) -> Any:
    """Build legacy binary labels from an engine.data bundle."""
    if not isinstance(data_bundle, Mapping):
        raise TypeError("data_bundle must be a mapping.")
    identity = data_bundle.get("identity")
    if identity is not None and not isinstance(identity, Mapping):
        raise LabelValidationError("data_bundle.identity must be a mapping.")

    predictions = data_bundle.get("setup_prediction_records", [])
    predictions_by_key: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    if isinstance(predictions, Sequence) and not isinstance(predictions, (str, bytes)):
        for prediction in predictions:
            if isinstance(prediction, Mapping):
                predictions_by_key[_record_key(prediction, identity)] = prediction

    candidates: List[Dict[str, Any]] = []
    seen_sources = set()
    source_records = data_bundle.get("setup_results", [])
    if not isinstance(source_records, Sequence) or isinstance(source_records, (str, bytes)):
        source_records = []
    if not source_records and isinstance(data_bundle.get("setup_labels"), Sequence):
        source_records = data_bundle.get("setup_labels", [])

    for record in source_records:
        if not isinstance(record, Mapping):
            continue
        merged = _merge_prediction_metadata(record, predictions_by_key, identity)
        merged.setdefault("label_source", "SETUP_RESULTS")
        key = _record_key(merged, identity)
        fingerprint = (
            key,
            parse_timestamp(_first_value(merged, ENTRY_TIME_FIELDS)),
            parse_timestamp(_first_value(merged, END_TIME_FIELDS)),
            normalize_outcome(merged.get("actual_outcome", merged.get("result"))),
        )
        if fingerprint in seen_sources:
            continue
        seen_sources.add(fingerprint)
        candidates.append(merged)

    result = build_trade_labels(candidates, identity=identity, include_report=True)
    report = dict(result["report"])
    report["source_record_count"] = len(candidates)
    report["bundle_status"] = data_bundle.get("status")
    if include_report:
        return {"labels": result["labels"], "report": report}
    return result["labels"]


def validate_label_collection(labels: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    seen: Dict[Tuple[str, str], Dict[str, Any]] = {}
    count = 0
    for index, label in enumerate(labels):
        count += 1
        validation = validate_label_record(label)
        if not validation["valid"]:
            errors.append({
                "index": index,
                "id": label.get("id") if isinstance(label, Mapping) else None,
                "errors": validation["errors"],
            })
            continue
        key = _record_key(label, None)
        previous = seen.get(key)
        if previous is not None and previous != dict(label):
            errors.append({"index": index, "id": label.get("id"), "errors": ["Duplicate setup id contains different data."]})
        else:
            seen[key] = dict(label)
    return {
        "valid": not errors,
        "record_count": count,
        "unique_label_count": len(seen),
        "error_count": len(errors),
        "errors": errors,
    }


def labels_available_as_of(
    labels: Iterable[Mapping[str, Any]],
    cutoff_time: Any,
) -> List[Dict[str, Any]]:
    """Return binary labels whose trade outcome was known by the cutoff."""
    cutoff = parse_timestamp(cutoff_time)
    if cutoff is None:
        raise ValueError("cutoff_time must be a valid timestamp.")
    available: List[Dict[str, Any]] = []
    for label in labels:
        if not isinstance(label, Mapping):
            continue
        known_at = parse_timestamp(label.get(LABEL_AVAILABLE_TIME_FIELD, label.get("outcome_known_at")))
        if known_at is not None and known_at <= cutoff:
            available.append(dict(label))
    return available


def labels_to_targets(labels: Iterable[Mapping[str, Any]]) -> List[int]:
    """Extract validated legacy binary targets."""
    targets: List[int] = []
    for label in labels:
        validation = validate_label_record(label)
        if not validation["valid"]:
            raise LabelValidationError(
                "Cannot create targets from an invalid label: " + "; ".join(validation["errors"])
            )
        targets.append(int(label["label"]))
    return targets


def split_feature_records_and_labels(
    feature_records: Iterable[Mapping[str, Any]],
    labels: Iterable[Mapping[str, Any]],
    *,
    id_field: str = "id",
) -> Tuple[List[Dict[str, Any]], List[int], List[Dict[str, Any]]]:
    normalized_labels: Dict[str, Dict[str, Any]] = {}
    for label in labels:
        validation = validate_label_record(label)
        if not validation["valid"]:
            raise LabelValidationError("Invalid label record: " + "; ".join(validation["errors"]))
        normalized_labels[str(label["id"])] = dict(label)

    aligned_features: List[Dict[str, Any]] = []
    targets: List[int] = []
    aligned_metadata: List[Dict[str, Any]] = []
    forbidden_fields = {
        id_field, "id", "trade_id", "setup_id", "trade_record_id", "runtime_trade_id",
        "user_id", "market", "strategy_id", "tradingbot_id", "actual_outcome", "label",
        "label_id", "label_target", "label_source", "label_schema_version", "outcome_name",
        "outcome_known_at", "outcome_status", "end_time", "exit_time", "exit_price", "exit",
        "result", "training_eligible", "predicted_probability_at_entry", "predicted_at",
        "prediction_context",
    }

    for feature_record in feature_records:
        if not isinstance(feature_record, Mapping):
            continue
        identifier = feature_record.get(id_field)
        if identifier is None:
            continue
        label = normalized_labels.get(str(identifier))
        if label is None:
            continue
        feature_copy = dict(feature_record)
        for forbidden_field in forbidden_fields:
            feature_copy.pop(forbidden_field, None)
        aligned_features.append(feature_copy)
        targets.append(int(label["label"]))
        aligned_metadata.append({
            "id": label["id"],
            "entry_time": label["entry_time"],
            "end_time": label["end_time"],
            "actual_outcome": label["actual_outcome"],
            "label_target": label["label_target"],
        })
    return aligned_features, targets, aligned_metadata


# ============================================================================
# AUTONOMOUS LABEL VALIDATION
# ============================================================================

def validate_autonomous_label_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate one WAIT/BUY/SELL decision label and its optional price targets."""
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(record, Mapping):
        return {"valid": False, "errors": ["Autonomous label must be a mapping."], "warnings": []}

    action = normalize_action(record.get("action_target"))
    if action not in AUTONOMOUS_ACTION_TO_INDEX:
        errors.append("action_target must be WAIT, BUY or SELL.")
    else:
        try:
            action_index = int(record.get("action_index"))
        except (TypeError, ValueError, OverflowError):
            action_index = None
        if action_index != AUTONOMOUS_ACTION_TO_INDEX[action]:
            errors.append("action_index does not match action_target.")

    decision_time = parse_timestamp(record.get("decision_time"))
    if decision_time is None:
        errors.append("decision_time is missing or invalid.")
    feature_cutoff = parse_timestamp(record.get("feature_cutoff_time"))
    if feature_cutoff is not None and decision_time is not None and feature_cutoff != decision_time:
        errors.append("feature_cutoff_time must equal decision_time.")

    if not isinstance(record.get("sample_id"), str) or not record["sample_id"].strip():
        errors.append("sample_id must be a non-empty string.")
    if record.get("target_schema") != AUTONOMOUS_TARGET_SCHEMA:
        errors.append("target_schema does not match the autonomous label schema.")

    sample_weight = record.get("sample_weight")
    try:
        sample_weight_value = float(sample_weight)
    except (TypeError, ValueError, OverflowError):
        sample_weight_value = float("nan")
    if not math.isfinite(sample_weight_value) or not 0.0 < sample_weight_value <= 1.0:
        errors.append("sample_weight must be greater than 0 and at most 1.")

    training_eligible = record.get("training_eligible")
    if not isinstance(training_eligible, bool):
        errors.append("training_eligible must be a boolean.")

    price_values = [_finite_positive_float(record.get(field_name)) for field_name in AUTONOMOUS_PRICE_TARGET_FIELDS]
    price_mask = record.get("price_target_mask")
    if not isinstance(price_mask, Mapping):
        errors.append("price_target_mask must be a mapping.")
        price_mask = {}

    if action in ("BUY", "SELL"):
        if any(value is None for value in price_values):
            errors.append("BUY/SELL labels require positive finite ENTRY, SL and TP targets.")
        elif action == "BUY" and not price_values[1] < price_values[0] < price_values[2]:
            errors.append("BUY targets must satisfy SL < ENTRY < TP.")
        elif action == "SELL" and not price_values[2] < price_values[0] < price_values[1]:
            errors.append("SELL targets must satisfy TP < ENTRY < SL.")
        for field_name in ("entry", "stop_loss", "take_profit"):
            if price_mask.get(field_name) is not True:
                errors.append(f"{field_name} price target mask must be true for {action}.")
    elif action == "WAIT":
        if any(value is not None for value in price_values):
            errors.append("WAIT labels must not contain ENTRY, SL or TP price targets.")
        if any(price_mask.get(field_name) is not False for field_name in ("entry", "stop_loss", "take_profit")):
            errors.append("WAIT price target masks must all be false.")
        if record.get("is_pseudo_label") is not True:
            errors.append("WAIT labels from untraded chart samples must be marked as pseudo labels.")
        if record.get("label_quality") != "HEURISTIC":
            errors.append("WAIT labels from untraded chart samples must declare HEURISTIC quality.")
        if training_eligible and record.get("heuristic_wait_training_enabled") is not True:
            errors.append("Heuristic WAIT samples cannot be training-eligible unless explicitly enabled.")

    entry_time = parse_timestamp(record.get("entry_time"))
    if action in ("BUY", "SELL"):
        if entry_time is None:
            errors.append("BUY/SELL labels require entry_time.")
        elif decision_time is not None and decision_time > entry_time:
            errors.append("decision_time cannot be later than entry_time.")

    outcome_name = normalize_outcome(record.get("outcome_target"))
    outcome_known_at = parse_timestamp(record.get("outcome_known_at"))
    if record.get("outcome_target") is not None:
        if outcome_name not in ("TP", "SL"):
            errors.append("outcome_target must be TP or SL when supplied.")
        if outcome_known_at is None:
            errors.append("outcome_known_at is required when outcome_target is supplied.")
        if entry_time is not None and outcome_known_at is not None and outcome_known_at < entry_time:
            errors.append("outcome_known_at cannot precede entry_time.")

    identity_presence = [record.get(name) is not None and bool(str(record.get(name)).strip()) for name in IDENTITY_FIELDS]
    if any(identity_presence) and not all(identity_presence):
        errors.append("Autonomous label identity must contain all four identity fields or none.")

    return {"valid": not errors, "errors": errors, "warnings": warnings}


def validate_autonomous_label_collection(
    labels: Iterable[Mapping[str, Any]],
) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    seen_samples: Dict[str, Dict[str, Any]] = {}
    decision_times: List[int] = []
    count = 0
    for index, record in enumerate(labels):
        count += 1
        validation = validate_autonomous_label_record(record)
        if not validation["valid"]:
            errors.append({
                "index": index,
                "sample_id": record.get("sample_id") if isinstance(record, Mapping) else None,
                "errors": validation["errors"],
            })
            continue
        sample_id = str(record["sample_id"])
        previous = seen_samples.get(sample_id)
        if previous is not None and previous != dict(record):
            errors.append({"index": index, "sample_id": sample_id, "errors": ["Duplicate sample_id has conflicting label data."]})
            continue
        seen_samples[sample_id] = dict(record)
        decision_times.append(int(record["decision_time"]))

    if decision_times != sorted(decision_times):
        errors.append({"index": None, "sample_id": None, "errors": ["Autonomous labels are not chronologically sorted."]})
    if len(decision_times) != len(set(decision_times)):
        errors.append({"index": None, "sample_id": None, "errors": ["Multiple autonomous labels share a decision_time."]})

    return {
        "valid": not errors,
        "record_count": count,
        "unique_sample_count": len(seen_samples),
        "error_count": len(errors),
        "errors": errors,
    }


# ============================================================================
# AUTONOMOUS LABEL CONSTRUCTION
# ============================================================================

def _identity_matches_record(
    record: Mapping[str, Any],
    identity: Mapping[str, str],
) -> Optional[str]:
    for field_name in IDENTITY_FIELDS:
        value = record.get(field_name)
        if value is None or not str(value).strip():
            return f"Missing {field_name}."
        normalized = str(value).strip().upper() if field_name == "market" else str(value).strip()
        expected = str(identity[field_name]).strip().upper() if field_name == "market" else str(identity[field_name]).strip()
        if normalized != expected:
            return f"Mismatched {field_name}."
    return None


def _timeline_decision_times(data_bundle: Mapping[str, Any]) -> set[int]:
    timeline = data_bundle.get("decision_timeline", [])
    if not isinstance(timeline, Sequence) or isinstance(timeline, (str, bytes)):
        return set()
    result: set[int] = set()
    for point in timeline:
        if isinstance(point, Mapping):
            timestamp = parse_timestamp(point.get("decision_time"))
            if timestamp is not None:
                result.add(timestamp)
    return result


def _build_manual_action_label(
    target: Mapping[str, Any],
    identity: Mapping[str, str],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    setup_id = _setup_identifier({"setup_id": target.get("setup_id")})
    if setup_id is None:
        return None, "Manual target has an invalid setup_id."
    if target.get("training_eligible") is not True:
        errors = target.get("validation_errors", [])
        reason = "; ".join(str(item) for item in errors) if isinstance(errors, Sequence) and not isinstance(errors, (str, bytes)) else ""
        return None, reason or "Manual target is not training-eligible."

    identity_error = _identity_matches_record(target, identity)
    if identity_error:
        return None, identity_error

    decision_time = parse_timestamp(target.get("decision_time"))
    entry_time = parse_timestamp(target.get("entry_time"))
    if decision_time is None or entry_time is None:
        return None, "Manual target requires valid decision_time and entry_time."
    if decision_time > entry_time:
        return None, "Manual target decision_time is later than entry_time."

    action = normalize_action(target.get("action_target"))
    if action not in ("BUY", "SELL"):
        return None, "Manual target action_target must be BUY or SELL."

    entry = _finite_positive_float(target.get("entry_target"))
    stop_loss = _finite_positive_float(target.get("stop_loss_target"))
    take_profit = _finite_positive_float(target.get("take_profit_target"))
    if entry is None or stop_loss is None or take_profit is None:
        return None, "Manual target requires positive finite ENTRY, SL and TP prices."
    if action == "BUY" and not stop_loss < entry < take_profit:
        return None, "Manual BUY target must satisfy SL < ENTRY < TP."
    if action == "SELL" and not take_profit < entry < stop_loss:
        return None, "Manual SELL target must satisfy TP < ENTRY < SL."

    end_time = parse_timestamp(target.get("end_time"))
    if end_time is not None and end_time < entry_time:
        return None, "Manual target end_time precedes entry_time."

    outcome = normalize_outcome(target.get("outcome_target"))
    outcome_eligible = bool(target.get("outcome_eligible")) and outcome in ("TP", "SL") and end_time is not None
    sample_id = str(target.get("sample_id") or f"MANUAL:{setup_id}")
    label: Dict[str, Any] = {
        "label_schema_version": AUTONOMOUS_LABEL_SCHEMA_VERSION,
        "target_schema": AUTONOMOUS_TARGET_SCHEMA,
        "sample_id": sample_id,
        "sample_type": "MANUAL_TRADE",
        "sample_origin": "MANUAL_LEARNING_SETUP",
        "label_source": str(target.get("target_source") or "MANUAL_LEARNING_SETUP"),
        **dict(identity),
        "setup_id": setup_id,
        "decision_time": decision_time,
        "feature_cutoff_time": decision_time,
        "entry_time": entry_time,
        "action_target": action,
        "action_index": AUTONOMOUS_ACTION_TO_INDEX[action],
        "entry_target": entry,
        "stop_loss_target": stop_loss,
        "take_profit_target": take_profit,
        "price_target_mask": {"entry": True, "stop_loss": True, "take_profit": True},
        "sample_weight": 1.0,
        "label_quality": "MANUAL",
        "is_pseudo_label": False,
        "training_eligible": True,
        "heuristic_wait_training_enabled": False,
        "outcome_target": outcome if outcome_eligible else None,
        "outcome_index": AUTONOMOUS_OUTCOME_TO_INDEX[outcome] if outcome_eligible else None,
        "outcome_known_at": end_time if outcome_eligible else None,
        "outcome_eligible": outcome_eligible,
        "outcome_status": str(target.get("outcome_status") or "UNKNOWN").upper(),
        "target_available_at": entry_time,
    }
    validation = validate_autonomous_label_record(label)
    if validation["errors"]:
        return None, "; ".join(validation["errors"])
    return label, None


def _build_wait_action_label(
    candidate: Mapping[str, Any],
    identity: Mapping[str, str],
    *,
    allow_heuristic_wait_training: bool,
    wait_sample_weight: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    identity_error = _identity_matches_record(candidate, identity)
    if identity_error:
        return None, identity_error
    decision_time = parse_timestamp(candidate.get("decision_time"))
    if decision_time is None:
        return None, "No-trade candidate has an invalid decision_time."
    if candidate.get("target") is not None or candidate.get("action_target") is not None:
        return None, "No-trade candidate already contains a target and cannot be relabelled."

    sample_id = str(candidate.get("sample_id") or f"NO_TRADE:{identity['market']}:{decision_time}")
    label: Dict[str, Any] = {
        "label_schema_version": AUTONOMOUS_LABEL_SCHEMA_VERSION,
        "target_schema": AUTONOMOUS_TARGET_SCHEMA,
        "sample_id": sample_id,
        "sample_type": "NO_TRADE_CANDIDATE",
        "sample_origin": "HISTORICAL_MARKET_CONTEXT",
        "label_source": "NO_TRADE_CANDIDATE_HEURISTIC",
        **dict(identity),
        "decision_time": decision_time,
        "feature_cutoff_time": decision_time,
        "entry_time": None,
        "action_target": "WAIT",
        "action_index": AUTONOMOUS_ACTION_TO_INDEX["WAIT"],
        "entry_target": None,
        "stop_loss_target": None,
        "take_profit_target": None,
        "price_target_mask": {"entry": False, "stop_loss": False, "take_profit": False},
        "sample_weight": float(wait_sample_weight),
        "label_quality": "HEURISTIC",
        "is_pseudo_label": True,
        "training_eligible": bool(allow_heuristic_wait_training),
        "heuristic_wait_training_enabled": bool(allow_heuristic_wait_training),
        "outcome_target": None,
        "outcome_index": None,
        "outcome_known_at": None,
        "outcome_eligible": False,
        "outcome_status": "NOT_APPLICABLE",
        "target_available_at": decision_time,
    }
    validation = validate_autonomous_label_record(label)
    if validation["errors"]:
        return None, "; ".join(validation["errors"])
    return label, None


def build_autonomous_labels_from_bundle(
    data_bundle: Mapping[str, Any],
    *,
    allow_heuristic_wait_training: bool = False,
    wait_sample_weight: float = DEFAULT_WAIT_SAMPLE_WEIGHT,
    wait_exclusion_seconds: int = DEFAULT_WAIT_EXCLUSION_SECONDS,
) -> Dict[str, Any]:
    """Build WAIT/BUY/SELL and ENTRY/SL/TP targets from a schema-v3 data bundle.

    BUY/SELL targets come from validated manual Learning trades. WAIT targets
    are explicitly marked heuristic because the absence of a manual trade is
    not proof that no valid market opportunity existed. Heuristic WAIT labels
    are excluded from training unless allow_heuristic_wait_training is enabled.
    """
    if not isinstance(data_bundle, Mapping):
        raise TypeError("data_bundle must be a mapping.")
    if int(data_bundle.get("schema_version", 0) or 0) < 3:
        raise LabelValidationError("Autonomous labels require a schema-v3 engine.data bundle.")

    if isinstance(wait_exclusion_seconds, bool) or int(wait_exclusion_seconds) < 0:
        raise ValueError("wait_exclusion_seconds must be a non-negative integer.")
    if isinstance(wait_sample_weight, bool):
        raise ValueError("wait_sample_weight must be a finite number.")
    weight = float(wait_sample_weight)
    if not math.isfinite(weight) or not 0.0 < weight <= 1.0:
        raise ValueError("wait_sample_weight must be greater than 0 and at most 1.")

    identity = _normalize_complete_identity(data_bundle.get("identity"))
    if str(data_bundle.get("market", "")).strip().upper() != identity["market"].upper():
        raise LabelValidationError("Bundle market does not match its customer identity.")

    manual_targets = data_bundle.get("manual_trade_targets", [])
    no_trade_candidates = data_bundle.get("no_trade_candidates", [])
    if not isinstance(manual_targets, Sequence) or isinstance(manual_targets, (str, bytes)):
        raise LabelValidationError("manual_trade_targets must be a sequence.")
    if not isinstance(no_trade_candidates, Sequence) or isinstance(no_trade_candidates, (str, bytes)):
        raise LabelValidationError("no_trade_candidates must be a sequence.")

    valid_timeline_times = _timeline_decision_times(data_bundle)
    labels: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    manual_groups: Dict[int, List[Mapping[str, Any]]] = {}
    duplicate_setup_ids: set[int] = set()
    seen_setup_ids: set[int] = set()

    for index, target in enumerate(manual_targets):
        if not isinstance(target, Mapping):
            excluded.append({"index": index, "sample_type": "MANUAL_TRADE", "reason": "Manual target must be a mapping."})
            continue
        setup_id = _setup_identifier({"setup_id": target.get("setup_id")})
        if setup_id is None:
            excluded.append({"index": index, "sample_type": "MANUAL_TRADE", "reason": "Invalid setup_id."})
            continue
        if setup_id in seen_setup_ids:
            duplicate_setup_ids.add(setup_id)
            continue
        seen_setup_ids.add(setup_id)
        decision_time = parse_timestamp(target.get("decision_time"))
        if decision_time is not None:
            manual_groups.setdefault(decision_time, []).append(target)

    for decision_time, targets_at_time in manual_groups.items():
        if len(targets_at_time) > 1:
            for target in targets_at_time:
                excluded.append({
                    "sample_id": str(target.get("sample_id") or f"MANUAL:{target.get('setup_id')}"),
                    "setup_id": target.get("setup_id"),
                    "decision_time": decision_time,
                    "sample_type": "MANUAL_TRADE",
                    "reason": "Multiple manual trades share one decision time; a single-action model target would be ambiguous.",
                })
            continue

        target = targets_at_time[0]
        setup_id = _setup_identifier({"setup_id": target.get("setup_id")})
        if decision_time not in valid_timeline_times:
            excluded.append({"sample_id": target.get("sample_id"), "setup_id": setup_id, "decision_time": decision_time, "sample_type": "MANUAL_TRADE", "reason": "Manual decision time is missing from decision_timeline."})
            continue
        if setup_id in duplicate_setup_ids:
            excluded.append({"sample_id": target.get("sample_id"), "setup_id": setup_id, "decision_time": decision_time, "sample_type": "MANUAL_TRADE", "reason": "Duplicate setup_id appears in manual_trade_targets."})
            continue
        label, reason = _build_manual_action_label(target, identity)
        if label is None:
            excluded.append({
                "sample_id": target.get("sample_id"),
                "setup_id": setup_id,
                "decision_time": decision_time,
                "sample_type": "MANUAL_TRADE",
                "reason": reason or "Manual target could not be labelled.",
            })
            continue
        labels.append(label)

    manual_decision_times = {
        int(label["decision_time"])
        for label in labels
        if label.get("sample_type") == "MANUAL_TRADE"
    }
    manual_trade_intervals: List[Tuple[int, int]] = []
    positive_times = set(manual_decision_times)
    maximum_decision_time = max(valid_timeline_times, default=0)
    for target in manual_targets:
        if not isinstance(target, Mapping):
            continue
        entry_time = parse_timestamp(target.get("entry_time"))
        end_time = parse_timestamp(target.get("end_time"))
        decision_time = parse_timestamp(target.get("decision_time"))
        if entry_time is not None:
            # An open trade remains active through the end of the available timeline.
            interval_end = end_time if end_time is not None else maximum_decision_time
            if interval_end >= entry_time:
                manual_trade_intervals.append((entry_time, interval_end))
            positive_times.add(entry_time)
        if decision_time is not None:
            positive_times.add(decision_time)

    seen_wait_times: set[int] = set()
    for index, candidate in enumerate(no_trade_candidates):
        if not isinstance(candidate, Mapping):
            excluded.append({"index": index, "sample_type": "NO_TRADE_CANDIDATE", "reason": "No-trade candidate must be a mapping."})
            continue
        decision_time = parse_timestamp(candidate.get("decision_time"))
        if decision_time is None:
            excluded.append({"index": index, "sample_type": "NO_TRADE_CANDIDATE", "reason": "Invalid decision_time."})
            continue
        if decision_time in seen_wait_times:
            excluded.append({"sample_id": candidate.get("sample_id"), "decision_time": decision_time, "sample_type": "NO_TRADE_CANDIDATE", "reason": "Duplicate no-trade decision time."})
            continue
        seen_wait_times.add(decision_time)
        if decision_time not in valid_timeline_times:
            excluded.append({"sample_id": candidate.get("sample_id"), "decision_time": decision_time, "sample_type": "NO_TRADE_CANDIDATE", "reason": "No-trade decision time is missing from decision_timeline."})
            continue
        if decision_time in manual_decision_times:
            excluded.append({"sample_id": candidate.get("sample_id"), "decision_time": decision_time, "sample_type": "NO_TRADE_CANDIDATE", "reason": "A manual trade already exists at this decision time."})
            continue
        if any(abs(decision_time - positive_time) <= int(wait_exclusion_seconds) for positive_time in positive_times):
            excluded.append({"sample_id": candidate.get("sample_id"), "decision_time": decision_time, "sample_type": "NO_TRADE_CANDIDATE", "reason": "Candidate is too close to a manual trade decision."})
            continue
        if any(start <= decision_time <= stop for start, stop in manual_trade_intervals):
            excluded.append({"sample_id": candidate.get("sample_id"), "decision_time": decision_time, "sample_type": "NO_TRADE_CANDIDATE", "reason": "Candidate falls inside a manually recorded trade interval."})
            continue
        label, reason = _build_wait_action_label(
            candidate,
            identity,
            allow_heuristic_wait_training=bool(allow_heuristic_wait_training),
            wait_sample_weight=weight,
        )
        if label is None:
            excluded.append({"sample_id": candidate.get("sample_id"), "decision_time": decision_time, "sample_type": "NO_TRADE_CANDIDATE", "reason": reason or "WAIT label could not be built."})
            continue
        labels.append(label)

    labels.sort(key=lambda item: (int(item["decision_time"]), str(item["sample_id"])))
    validation = validate_autonomous_label_collection(labels)
    if not validation["valid"]:
        raise LabelValidationError(
            "Autonomous label collection is invalid: "
            + "; ".join(
                f"{item.get('sample_id') or item.get('index')}: {', '.join(item.get('errors', []))}"
                for item in validation["errors"]
            )
        )

    eligible_labels = [dict(label) for label in labels if label.get("training_eligible") is True]
    action_counts = {
        action: sum(1 for label in labels if label.get("action_target") == action)
        for action in AUTONOMOUS_ACTION_CLASSES
    }
    eligible_action_counts = {
        action: sum(1 for label in eligible_labels if label.get("action_target") == action)
        for action in AUTONOMOUS_ACTION_CLASSES
    }
    report = {
        "schema_version": AUTONOMOUS_LABEL_SCHEMA_VERSION,
        "target_schema": AUTONOMOUS_TARGET_SCHEMA,
        "input_manual_target_count": len(manual_targets),
        "input_no_trade_candidate_count": len(no_trade_candidates),
        "label_count": len(labels),
        "training_eligible_count": len(eligible_labels),
        "excluded_count": len(excluded),
        "action_counts": action_counts,
        "training_eligible_action_counts": eligible_action_counts,
        "heuristic_wait_training_enabled": bool(allow_heuristic_wait_training),
        "wait_sample_weight": weight,
        "wait_exclusion_seconds": int(wait_exclusion_seconds),
        "action_mapping": dict(AUTONOMOUS_ACTION_TO_INDEX),
        "outcome_mapping": dict(AUTONOMOUS_OUTCOME_TO_INDEX),
        "validation": validation,
        "excluded": excluded,
        "warnings": [
            "WAIT labels are heuristic because no manual trade does not prove that no valid opportunity existed."
        ] if no_trade_candidates else [],
    }
    result = {
        "schema_version": AUTONOMOUS_LABEL_SCHEMA_VERSION,
        "target_schema": AUTONOMOUS_TARGET_SCHEMA,
        "action_classes": list(AUTONOMOUS_ACTION_CLASSES),
        "action_mapping": dict(AUTONOMOUS_ACTION_TO_INDEX),
        "price_target_fields": list(AUTONOMOUS_PRICE_TARGET_FIELDS),
        "labels": labels,
        "training_labels": eligible_labels,
        "excluded": excluded,
        "report": report,
    }
    return result


def autonomous_labels_to_targets(
    labels: Iterable[Mapping[str, Any]],
    *,
    training_only: bool = True,
) -> Dict[str, Any]:
    """Convert autonomous label records to aligned action and price target arrays."""
    selected: List[Mapping[str, Any]] = []
    for label in labels:
        if not isinstance(label, Mapping):
            continue
        if training_only and label.get("training_eligible") is not True:
            continue
        validation = validate_autonomous_label_record(label)
        if not validation["valid"]:
            raise LabelValidationError(
                "Cannot create targets from an invalid autonomous label: "
                + "; ".join(validation["errors"])
            )
        selected.append(label)

    return {
        "sample_ids": [str(label["sample_id"]) for label in selected],
        "decision_times": [int(label["decision_time"]) for label in selected],
        "action_targets": [int(label["action_index"]) for label in selected],
        "price_targets": [
            [
                float(label["entry_target"]) if label.get("entry_target") is not None else 0.0,
                float(label["stop_loss_target"]) if label.get("stop_loss_target") is not None else 0.0,
                float(label["take_profit_target"]) if label.get("take_profit_target") is not None else 0.0,
            ]
            for label in selected
        ],
        "price_target_masks": [
            [
                bool(label["price_target_mask"].get("entry")),
                bool(label["price_target_mask"].get("stop_loss")),
                bool(label["price_target_mask"].get("take_profit")),
            ]
            for label in selected
        ],
        "sample_weights": [float(label["sample_weight"]) for label in selected],
        "outcome_targets": [
            int(label["outcome_index"]) if label.get("outcome_index") is not None else -1
            for label in selected
        ],
        "outcome_available_times": [
            int(label["outcome_known_at"]) if label.get("outcome_known_at") is not None else None
            for label in selected
        ],
        "metadata": [dict(label) for label in selected],
    }


# ============================================================================
# PUBLIC COMPATIBILITY ALIASES
# ============================================================================

create_trade_label = build_trade_label
create_trade_labels = build_trade_labels
build_labels = build_trade_labels
filter_labels_as_of = labels_available_as_of
build_autonomous_labels = build_autonomous_labels_from_bundle
build_autonomous_targets = build_autonomous_labels_from_bundle


__all__ = [
    "LABEL_SCHEMA_VERSION",
    "LABEL_TARGET_NAME",
    "LABEL_VALUE_FIELD",
    "LABEL_AVAILABLE_TIME_FIELD",
    "ENTRY_TIME_FIELDS",
    "END_TIME_FIELDS",
    "PREDICTION_TIME_FIELDS",
    "PREDICTION_PROBABILITY_FIELDS",
    "IDENTITY_FIELDS",
    "AUTONOMOUS_LABEL_SCHEMA_VERSION",
    "AUTONOMOUS_TARGET_SCHEMA",
    "AUTONOMOUS_ACTION_TARGET_NAME",
    "AUTONOMOUS_PRICE_TARGET_FIELDS",
    "AUTONOMOUS_ACTION_CLASSES",
    "AUTONOMOUS_ACTION_TO_INDEX",
    "AUTONOMOUS_INDEX_TO_ACTION",
    "AUTONOMOUS_OUTCOME_TO_INDEX",
    "DEFAULT_WAIT_SAMPLE_WEIGHT",
    "DEFAULT_WAIT_EXCLUSION_SECONDS",
    "LabelError",
    "LabelValidationError",
    "LabelBuildResult",
    "parse_timestamp",
    "normalize_probability",
    "normalize_outcome",
    "normalize_action",
    "normalize_status",
    "classify_trade_record",
    "build_trade_label",
    "create_trade_label",
    "build_trade_labels",
    "create_trade_labels",
    "build_labels",
    "validate_label_record",
    "build_labels_from_bundle",
    "validate_label_collection",
    "labels_available_as_of",
    "filter_labels_as_of",
    "labels_to_targets",
    "split_feature_records_and_labels",
    "validate_autonomous_label_record",
    "validate_autonomous_label_collection",
    "build_autonomous_labels_from_bundle",
    "build_autonomous_labels",
    "build_autonomous_targets",
    "autonomous_labels_to_targets",
]
