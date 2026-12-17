"""Build point-in-time-safe numerical datasets for TP-before-SL learning."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

from bisect import bisect_left, bisect_right
import hashlib
import json
import math
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from .settings import (
        ACTION_CLASSES,
        ACTION_TO_INDEX,
        INDEX_TO_ACTION,
        MARKET_EVENT_TYPES,
        MODEL_TARGET_SCHEMA,
        PATTERN_CATEGORY_ID_TO_NAME,
        PRICE_TARGET_FIELDS,
        PRICE_TARGET_UNITS,
        AUTONOMOUS_OUTCOME_UNKNOWN as SETTINGS_AUTONOMOUS_OUTCOME_UNKNOWN,
        SUPPORTED_TIMEFRAMES,
        TIMEFRAME_SECONDS,
    )
except ImportError:
    try:
        from engine.settings import (
            ACTION_CLASSES,
            ACTION_TO_INDEX,
            INDEX_TO_ACTION,
            MARKET_EVENT_TYPES,
            MODEL_TARGET_SCHEMA,
            PATTERN_CATEGORY_ID_TO_NAME,
            PRICE_TARGET_FIELDS,
            PRICE_TARGET_UNITS,
            AUTONOMOUS_OUTCOME_UNKNOWN as SETTINGS_AUTONOMOUS_OUTCOME_UNKNOWN,
            SUPPORTED_TIMEFRAMES,
            TIMEFRAME_SECONDS,
        )
    except ImportError:
        ACTION_CLASSES = ("BUY", "SELL")
        ACTION_TO_INDEX = {"BUY": 0, "SELL": 1}
        INDEX_TO_ACTION = {0: "BUY", 1: "SELL"}
        MODEL_TARGET_SCHEMA = "AUTONOMOUS_ACTION_ENTRY_SL_TP_V2"
        PRICE_TARGET_FIELDS = ("entry", "stop_loss", "take_profit")
        PRICE_TARGET_UNITS = "ATR_OFFSETS_FROM_LAST_CLOSED_CLOSE"
        SETTINGS_AUTONOMOUS_OUTCOME_UNKNOWN = -1
        SUPPORTED_TIMEFRAMES = ("M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1")
        TIMEFRAME_SECONDS = {
            "M1": 60,
            "M5": 300,
            "M15": 900,
            "M30": 1800,
            "H1": 3600,
            "H4": 14400,
            "D1": 86400,
            "W1": 604800,
        }
        PATTERN_CATEGORY_ID_TO_NAME = {
            0: "LEVELS",
            1: "TRENDLINES_TREND_CHANNELS",
            2: "PARALLEL_PATTERNS",
            3: "TRIANGLES_WEDGES",
            4: "PENNANTS",
            5: "MULTI_PIVOT_PATTERNS",
            6: "COMPLEX_STRUCTURAL_PATTERNS",
            7: "CANDLESTICK_PATTERNS",
            8: "WAVE_PATTERNS",
            9: "HARMONIC_PATTERNS",
        }
        MARKET_EVENT_TYPES = (
            "BREAKOUT",
            "FALSE_BREAKOUT",
            "RETEST",
            "REJECTION",
            "LIQUIDITY_SWEEP",
        )


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

DATASET_SCHEMA_VERSION = 1
FEATURE_SCHEMA_VERSION = 1
DATASET_TARGET = "TP_BEFORE_SL"
OUTCOME_SL_FIRST = 0
OUTCOME_TP_FIRST = 1
PATTERN_HASH_BUCKETS = 64
EVENT_HASH_BUCKETS = 32
DEFAULT_SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
DEFAULT_NEGATIVE_SAMPLE_EVERY = 24
DEFAULT_NEGATIVE_EXCLUSION_SECONDS = 1800
MAX_FEATURE_VALUE = 1_000_000.0
_PATTERN_ID_LENGTH = 4
_IDENTITY_FIELDS = ("user_id", "market", "strategy_id", "tradingbot_id")


# ============================================================================
# ERRORS AND DATA TYPES
# ============================================================================

class DatasetError(RuntimeError):
    """Base exception for dataset construction errors."""


class DatasetValidationError(DatasetError, ValueError):
    """Raised when dataset inputs violate the training data contract."""


class DatasetDependencyError(DatasetError, ImportError):
    """Raised when a required engine dependency is unavailable."""


class _PhaseBProgress:
    """Report monotonic overall progress for Phase B (20-40 percent)."""

    def __init__(
        self,
        callback: Optional[Callable[[int, str, str], None]],
    ) -> None:
        self.callback = callback
        self.started_at = time.perf_counter()
        self.last_progress = 19
        self.current_stage = "B0/8 START"
        self._callback_warning_emitted = False

    def update(self, progress: float, stage: str, message: str) -> None:
        """Emit an integer progress value within the Phase B range."""
        self.current_stage = str(stage)
        normalized = max(20, min(40, int(round(float(progress)))))
        if normalized <= self.last_progress:
            return

        self.last_progress = normalized
        if self.callback is None:
            return

        try:
            self.callback(
                normalized,
                f"Phase B | {self.current_stage}",
                str(message),
            )
        except Exception as error:
            if not self._callback_warning_emitted:
                print(
                    f"[TRAIN][WARNING] Phase B progress callback failed: {error}",
                    flush=True,
                )
                self._callback_warning_emitted = True

    def update_fraction(
        self,
        start: float,
        end: float,
        current: int,
        total: int,
        stage: str,
        message: str,
    ) -> None:
        """Map a loop's progress into a Phase B percentage interval."""
        if total <= 0:
            self.update(end, stage, message)
            return
        fraction = max(0.0, min(1.0, float(current) / float(total)))
        self.update(
            float(start) + (float(end) - float(start)) * fraction,
            stage,
            message,
        )

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.perf_counter() - self.started_at)


# ============================================================================
# VALUE NORMALIZATION
# ============================================================================

def _finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _finite_int(value: Any) -> Optional[int]:
    number = _finite_float(value)
    if number is None:
        return None
    try:
        return int(number)
    except (OverflowError, ValueError):
        return None


def parse_timestamp(value: Any) -> Optional[int]:
    """Convert Unix seconds, milliseconds, datetime or ISO text to UTC seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = _finite_float(value)
        if number is None:
            return None
        if abs(number) >= 100_000_000_000:
            number /= 1000.0
        try:
            return int(number)
        except (OverflowError, ValueError):
            return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        numeric = _finite_float(text)
        if numeric is not None:
            return parse_timestamp(numeric)
        normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            parsed = datetime.fromisoformat(normalized)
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


def _get_value(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _record_dict(record: Any) -> Dict[str, Any]:
    if isinstance(record, Mapping):
        return dict(record)
    if is_dataclass(record):
        try:
            return asdict(record)
        except (TypeError, ValueError):
            pass
    raw = _get_value(record, "raw")
    result = dict(raw) if isinstance(raw, Mapping) else {}
    for field_name in (
        "setup_id",
        "trade_id",
        "direction",
        "setup_timeframe",
        "entry_timeframe",
        "resolution_timeframe",
        "decision_time",
        "entry_candle_time",
        "entry_time",
        "anchor_time",
        "anchor_price",
        "breakout_time",
        "breakout",
        "entry",
        "sl",
        "tp",
        "rr_mode",
        "exit_time",
        "actual_outcome",
        "outcome_known_at",
        "outcome_status",
        "validation_errors",
    ):
        value = _get_value(record, field_name)
        if value is not None:
            result[field_name] = value
    return result


def _clip(value: Any, lower: float = -MAX_FEATURE_VALUE, upper: float = MAX_FEATURE_VALUE) -> float:
    number = _finite_float(value)
    if number is None:
        return 0.0
    return float(min(max(number, lower), upper))


def _normalize_timeframe(value: Any) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).strip().upper()
    return normalized if normalized in TIMEFRAME_SECONDS else None


def _normalize_direction(value: Any) -> Optional[str]:
    normalized = str(value or "").strip().upper()
    if normalized in {"BUY", "LONG"}:
        return "LONG"
    if normalized in {"SELL", "SHORT"}:
        return "SHORT"
    return None


def _stable_hash(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _normalize_identity(identity: Optional[Mapping[str, Any]]) -> Optional[Dict[str, str]]:
    if identity is None:
        return None
    if not isinstance(identity, Mapping):
        raise DatasetValidationError("identity must be a mapping.")
    result: Dict[str, str] = {}
    for field_name in _IDENTITY_FIELDS:
        value = identity.get(field_name)
        if value is None or not str(value).strip():
            raise DatasetValidationError(
                "Customer identity is incomplete; missing " + field_name + "."
            )
        normalized = str(value).strip()
        if field_name == "market":
            normalized = normalized.upper()
        result[field_name] = normalized
    return result


def _derive_identity_from_setups(
    setups: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, str]]:
    discovered: Optional[Dict[str, str]] = None
    records_with_identity = 0
    records_without_identity = 0
    for setup in setups:
        nested = setup.get("identity")
        nested_identity = nested if isinstance(nested, Mapping) else {}
        raw = setup.get("raw")
        raw_identity = raw if isinstance(raw, Mapping) else {}
        supplied = {
            field_name: (
                setup.get(field_name)
                if setup.get(field_name) is not None
                else nested_identity.get(field_name, raw_identity.get(field_name))
            )
            for field_name in _IDENTITY_FIELDS
        }
        present = [value is not None and str(value).strip() for value in supplied.values()]
        if not any(present):
            records_without_identity += 1
            continue
        if not all(present):
            raise DatasetValidationError(
                "A setup contains a partial customer identity; dataset scope cannot be verified."
            )
        current = _normalize_identity(supplied)
        records_with_identity += 1
        if discovered is None:
            discovered = current
        elif discovered != current:
            raise DatasetValidationError(
                "Setups from different customer identities cannot share one dataset."
            )
    if discovered is not None and records_without_identity:
        raise DatasetValidationError(
            "Some setups are missing identity fields while others contain them; refusing a mixed-scope dataset."
        )
    return discovered


def _identity_matches(
    record: Mapping[str, Any],
    identity: Optional[Mapping[str, str]],
) -> bool:
    if identity is None:
        return True
    nested = record.get("identity")
    nested_identity = nested if isinstance(nested, Mapping) else {}
    has_identity = any(
        record.get(field_name) is not None or nested_identity.get(field_name) is not None
        for field_name in _IDENTITY_FIELDS
    )
    if not has_identity:
        return False
    raw = record.get("raw")
    raw_identity = raw if isinstance(raw, Mapping) else {}
    for field_name in _IDENTITY_FIELDS:
        direct_value = record.get(field_name)
        nested_value = nested_identity.get(field_name)
        raw_value = raw_identity.get(field_name)
        values = [value for value in (direct_value, nested_value, raw_value) if value is not None]
        if not values:
            return False
        expected = identity[field_name]
        for value in values:
            normalized = str(value).strip()
            if field_name == "market":
                normalized = normalized.upper()
            if normalized != expected:
                return False
    return True


# ============================================================================
# OPTIONAL ENGINE INTEGRATION
# ============================================================================

def _load_feature_functions() -> Dict[str, Any]:
    failures: List[str] = []
    module_names = ("engine.features", ".features")
    for module_name in module_names:
        try:
            if module_name.startswith("."):
                from importlib import import_module
                module = import_module(module_name, package=__package__)
            else:
                from importlib import import_module
                module = import_module(module_name)
            required = ("market_state_at", "market_state_metadata_at", "atr_at", "current_price_at")
            missing = [name for name in required if not callable(getattr(module, name, None))]
            if missing:
                failures.append(f"{module_name} is missing {', '.join(missing)}")
                continue
            return {name: getattr(module, name) for name in required}
        except Exception as error:
            failures.append(f"{module_name}: {error}")
    raise DatasetDependencyError(
        "The numerical feature engine is unavailable: " + "; ".join(failures)
    )


def _load_label_functions() -> Dict[str, Any]:
    failures: List[str] = []
    module_names = ("engine.labels", ".labels")
    for module_name in module_names:
        try:
            from importlib import import_module
            module = (
                import_module(module_name, package=__package__)
                if module_name.startswith(".")
                else import_module(module_name)
            )
            required = ("build_trade_label", "build_labels_from_bundle", "validate_label_record")
            missing = [name for name in required if not callable(getattr(module, name, None))]
            if missing:
                failures.append(f"{module_name} is missing {', '.join(missing)}")
                continue
            return {name: getattr(module, name) for name in required}
        except Exception as error:
            failures.append(f"{module_name}: {error}")
    raise DatasetDependencyError(
        "The trade-label engine is unavailable: " + "; ".join(failures)
    )


# ============================================================================
# CANDLE AND SETUP NORMALIZATION
# ============================================================================

def _normalize_candle_time(candle: Any) -> Optional[int]:
    return parse_timestamp(_get_value(candle, "time"))


def _normalize_candle_map(
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]],
) -> Dict[str, List[Any]]:
    if candles_by_timeframe is None:
        return {timeframe: [] for timeframe in SUPPORTED_TIMEFRAMES}
    if not isinstance(candles_by_timeframe, Mapping):
        raise DatasetValidationError("candles_by_timeframe must be a mapping.")

    normalized: Dict[str, List[Any]] = {}
    for raw_timeframe, candles in candles_by_timeframe.items():
        timeframe = _normalize_timeframe(raw_timeframe)
        if timeframe is None:
            continue
        if candles is None:
            normalized[timeframe] = []
            continue
        if isinstance(candles, (str, bytes)) or not isinstance(candles, Sequence):
            raise DatasetValidationError(
                f"Candles for {timeframe} must be a sequence."
            )
        valid = [candle for candle in candles if _normalize_candle_time(candle) is not None]
        valid.sort(key=lambda candle: int(_normalize_candle_time(candle) or 0))
        normalized[timeframe] = valid

    return {
        timeframe: list(normalized.get(timeframe, []))
        for timeframe in SUPPORTED_TIMEFRAMES
    }


def _closed_candles_at(
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    decision_time: int,
) -> Dict[str, List[Any]]:
    result: Dict[str, List[Any]] = {}
    for timeframe in SUPPORTED_TIMEFRAMES:
        duration = int(TIMEFRAME_SECONDS[timeframe])
        result[timeframe] = [
            candle
            for candle in candles_by_timeframe.get(timeframe, [])
            if (timestamp := _normalize_candle_time(candle)) is not None
            and timestamp + duration <= int(decision_time)
        ]
    return result


def _setup_identifier(setup: Mapping[str, Any]) -> str:
    """Return the single current dynamic ID of a manual setup."""
    value = setup.get("id")

    if value is None or isinstance(value, bool) or not str(value).strip():
        raise DatasetValidationError(
            "Every setup requires a non-empty id."
        )

    text = str(value).strip()

    if not text.isdigit() or int(text) <= 0:
        raise DatasetValidationError(
            "Every setup id must be a positive integer."
        )

    return str(int(text))
    
def _setup_decision_time(setup: Mapping[str, Any]) -> Optional[int]:
    for field_name in ("decision_time", "predicted_at", "prediction_time", "entry_time", "entry_candle_time"):
        value = parse_timestamp(setup.get(field_name))
        if value is not None:
            return value
    return None


def _setup_entry_time(setup: Mapping[str, Any]) -> Optional[int]:
    for field_name in ("entry_time", "entry_candle_time", "opened_at", "entry_timestamp"):
        value = parse_timestamp(setup.get(field_name))
        if value is not None:
            return value
    return None


def _setup_zones(setup: Mapping[str, Any]) -> List[Dict[str, Any]]:
    zones = setup.get("zones", [])
    if not isinstance(zones, Sequence) or isinstance(zones, (str, bytes)):
        return []
    return [dict(zone) for zone in zones if isinstance(zone, Mapping)]


def _timeframe_candles_for_setup(
    setup_id: str,
    setup: Mapping[str, Any],
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    point_in_time_candles_by_setup: Optional[Mapping[str, Any]],
    decision_time: int,
) -> Dict[str, List[Any]]:
    if isinstance(point_in_time_candles_by_setup, Mapping):
        raw_frames = point_in_time_candles_by_setup.get(setup_id)
        if isinstance(raw_frames, Mapping):
            normalized = _normalize_candle_map(raw_frames)
            return _closed_candles_at(normalized, decision_time)
    return _closed_candles_at(candles_by_timeframe, decision_time)


# ============================================================================
# POINT-IN-TIME MARKET CONTEXT
# ============================================================================

def _point_in_time_records(
    records: Any,
    decision_time: int,
    *,
    time_fields: Sequence[str],
    recognition_field: str = "recognized_at",
) -> List[Dict[str, Any]]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        return []
    result: List[Dict[str, Any]] = []
    for item in records:
        if not isinstance(item, Mapping):
            continue
        recognized_at = parse_timestamp(item.get(recognition_field))
        if recognized_at is None or recognized_at > decision_time:
            continue
        event_time = None
        for field_name in time_fields:
            event_time = parse_timestamp(item.get(field_name))
            if event_time is not None:
                break
        if event_time is not None and event_time > decision_time:
            continue
        result.append(dict(item))
    return result


def _memory_for_setup(
    bundle: Optional[Mapping[str, Any]],
    setup_id: str,
    decision_time: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not isinstance(bundle, Mapping):
        return [], []
    memory = bundle.get("market_memory_by_setup", {})
    record = memory.get(setup_id, {}) if isinstance(memory, Mapping) else {}
    if not isinstance(record, Mapping):
        record = {}

    patterns = _point_in_time_records(
        record.get("patterns", []),
        decision_time,
        time_fields=("occurrence_end", "occurrence_start", "event_time"),
    )
    valid_patterns: List[Dict[str, Any]] = []
    for pattern in patterns:
        occurrence_end = parse_timestamp(pattern.get("occurrence_end"))
        recognized_at = parse_timestamp(pattern.get("recognized_at"))
        if occurrence_end is None or recognized_at is None:
            continue
        if recognized_at < occurrence_end or recognized_at > decision_time:
            continue
        pattern_id = str(pattern.get("pattern_id", "")).strip()
        if len(pattern_id) != _PATTERN_ID_LENGTH or not pattern_id.isdigit():
            continue
        valid_patterns.append(pattern)

    events = _point_in_time_records(
        record.get("events", []),
        decision_time,
        time_fields=("event_time", "recognized_at"),
    )
    return valid_patterns, events


def _relevance_for_setup(
    bundle: Optional[Mapping[str, Any]],
    setup_id: str,
    decision_time: int,
) -> Dict[str, Any]:
    if not isinstance(bundle, Mapping):
        return {}
    relevance_map = bundle.get("relevance_by_setup")
    relevance_root = bundle.get("relevance", {})
    if not isinstance(relevance_map, Mapping) and isinstance(relevance_root, Mapping):
        relevance_map = relevance_root.get("by_setup", {})
    if not isinstance(relevance_map, Mapping):
        return {}
    item = relevance_map.get(setup_id, {})
    if not isinstance(item, Mapping):
        return {}
    result = dict(item)
    result["patterns_known_at_entry"] = _point_in_time_records(
        item.get("patterns_known_at_entry", []),
        decision_time,
        time_fields=("occurrence_end", "occurrence_start"),
    )
    result["events_known_at_entry"] = _point_in_time_records(
        item.get("events_known_at_entry", []),
        decision_time,
        time_fields=("event_time",),
    )
    result["patterns_during_trade"] = []
    result["events_during_trade"] = []
    return result


def _merge_known_context(
    memory_patterns: Sequence[Mapping[str, Any]],
    memory_events: Sequence[Mapping[str, Any]],
    relevance: Mapping[str, Any],
    decision_time: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    pattern_records: Dict[str, Dict[str, Any]] = {}
    for record in list(memory_patterns) + list(relevance.get("patterns_known_at_entry", [])):
        if not isinstance(record, Mapping):
            continue
        recognized_at = parse_timestamp(record.get("recognized_at"))
        occurrence_end = parse_timestamp(record.get("occurrence_end"))
        if recognized_at is None or occurrence_end is None:
            continue
        occurrence_start = parse_timestamp(record.get("occurrence_start"))
        if recognized_at < occurrence_end or recognized_at > decision_time:
            continue
        if occurrence_start is not None and occurrence_start > occurrence_end:
            continue
        pattern_id = str(record.get("pattern_id", "")).strip()
        if len(pattern_id) != _PATTERN_ID_LENGTH or not pattern_id.isdigit():
            continue
        key = str(record.get("occurrence_id") or record.get("record_id") or f"{pattern_id}:{occurrence_end}")
        pattern_records[key] = dict(record)

    event_records: Dict[str, Dict[str, Any]] = {}
    for record in list(memory_events) + list(relevance.get("events_known_at_entry", [])):
        if not isinstance(record, Mapping):
            continue
        recognized_at = parse_timestamp(record.get("recognized_at"))
        if recognized_at is None or recognized_at > decision_time:
            continue
        key = str(record.get("event_id") or record.get("record_id") or f"{record.get('event_type')}:{recognized_at}")
        event_records[key] = dict(record)

    return list(pattern_records.values()), list(event_records.values())


# ============================================================================
# NUMERICAL FEATURE SCHEMA
# ============================================================================

def _build_feature_names() -> List[str]:
    names: List[str] = []
    for timeframe in SUPPORTED_TIMEFRAMES:
        names.extend(
            f"market.{timeframe}.feature_{index:02d}"
            for index in range(20)
        )
    names.extend(
        (
            "calendar.day_sin",
            "calendar.day_cos",
            "calendar.weekday_sin",
            "calendar.weekday_cos",
        )
    )
    names.extend(("setup.direction_long", "setup.direction_short"))
    for field_name in ("setup_timeframe", "entry_timeframe", "resolution_timeframe"):
        names.extend(f"setup.{field_name}.{timeframe}" for timeframe in SUPPORTED_TIMEFRAMES)
    names.extend(
        (
            "setup.anchor_offset_atr",
            "setup.breakout_offset_atr",
            "setup.entry_offset_atr",
            "setup.stop_offset_atr",
            "setup.target_offset_atr",
            "setup.anchor_price_available",
            "setup.breakout_price_available",
            "setup.entry_price_available",
            "setup.stop_price_available",
            "setup.target_price_available",
            "setup.risk_distance_atr",
            "setup.reward_distance_atr",
            "setup.reward_risk_ratio",
            "setup.anchor_age_units",
            "setup.anchor_time_available",
            "setup.breakout_age_units",
            "setup.breakout_time_available",
            "setup.support_zone_count",
            "setup.resistance_zone_count",
            "setup.nearest_support_distance_atr",
            "setup.nearest_support_available",
            "setup.nearest_resistance_distance_atr",
            "setup.nearest_resistance_available",
        )
    )
    names.extend(
        f"market.pattern_category.{category_id}"
        for category_id in sorted(PATTERN_CATEGORY_ID_TO_NAME)
    )
    names.extend(f"market.pattern_hash_{index:02d}" for index in range(PATTERN_HASH_BUCKETS))
    names.extend(f"market.event_hash_{index:02d}" for index in range(EVENT_HASH_BUCKETS))
    names.extend(
        (
            "market.known_pattern_count",
            "market.known_event_count",
            "market.pattern_relevance_mean",
            "market.pattern_relevance_max",
            "market.latest_pattern_age_days_log",
            "market.latest_event_age_days_log",
        )
    )
    names.extend(f"market.timeframe_available.{timeframe}" for timeframe in SUPPORTED_TIMEFRAMES)
    names.extend(f"market.timeframe_history_fraction.{timeframe}" for timeframe in SUPPORTED_TIMEFRAMES)
    return names


LEGACY_FEATURE_NAMES = tuple(_build_feature_names())
LEGACY_FEATURE_COUNT = len(LEGACY_FEATURE_NAMES)
FEATURE_NAMES = LEGACY_FEATURE_NAMES
FEATURE_COUNT = LEGACY_FEATURE_COUNT


def _market_state_feature_block(
    candles: Mapping[str, Sequence[Any]],
    decision_time: int,
    feature_functions: Mapping[str, Any],
) -> Tuple[List[float], Dict[str, Any]]:
    state = feature_functions["market_state_at"](dict(candles), int(decision_time))
    array = np.asarray(state, dtype=np.float32).reshape(-1)
    expected = 20 * len(SUPPORTED_TIMEFRAMES) + 4
    if array.size != expected:
        raise DatasetValidationError(
            f"market_state_at returned {array.size} values; expected {expected}."
        )
    if not np.all(np.isfinite(array)):
        raise DatasetValidationError("Market-state features contain NaN or infinity.")
    metadata = feature_functions["market_state_metadata_at"](
        dict(candles), int(decision_time)
    )
    return [float(value) for value in array], dict(metadata)


def _direction_and_timeframe_features(setup: Mapping[str, Any]) -> List[float]:
    values: List[float] = []
    direction = _normalize_direction(setup.get("direction"))
    values.extend([1.0 if direction == "LONG" else 0.0, 1.0 if direction == "SHORT" else 0.0])
    for field_name in ("setup_timeframe", "entry_timeframe", "resolution_timeframe"):
        selected = _normalize_timeframe(setup.get(field_name))
        values.extend([1.0 if selected == timeframe else 0.0 for timeframe in SUPPORTED_TIMEFRAMES])
    return values


def _setup_level_features(
    setup: Mapping[str, Any],
    candles: Mapping[str, Sequence[Any]],
    decision_time: int,
    feature_functions: Mapping[str, Any],
) -> List[float]:
    current_price = _finite_float(
        feature_functions["current_price_at"](dict(candles), int(decision_time))
    )
    market_price_available = current_price is not None
    timeframe = (
        _normalize_timeframe(setup.get("entry_timeframe"))
        or _normalize_timeframe(setup.get("setup_timeframe"))
    )
    atr = _finite_float(feature_functions["atr_at"](dict(candles), int(decision_time)))
    if atr is None or atr <= 0.0:
        atr = None
    if current_price is None or not math.isfinite(current_price):
        current_price = _finite_float(setup.get("entry"))
    if current_price is None:
        current_price = _finite_float(setup.get("anchor_price"))
    if atr is None:
        atr = max(abs(current_price or 0.0) * 1e-8, 1e-8)
    atr_available = 1.0 if market_price_available else 0.0

    direction = _normalize_direction(setup.get("direction"))
    sign = 1.0 if direction == "LONG" else -1.0 if direction == "SHORT" else 1.0
    price_fields = ("anchor_price", "breakout", "entry", "sl", "tp")
    normalized_levels: List[float] = []
    masks: List[float] = []
    for field_name in price_fields:
        price = _finite_float(setup.get(field_name))
        available = price is not None and current_price is not None and atr_available > 0.0
        if available:
            normalized_levels.append(_clip(((price - current_price) / atr) * sign, -100.0, 100.0))
            masks.append(1.0)
        else:
            normalized_levels.append(0.0)
            masks.append(0.0)

    entry = _finite_float(setup.get("entry"))
    stop = _finite_float(setup.get("sl"))
    target = _finite_float(setup.get("tp"))
    risk = (abs(entry - stop) / atr) if atr_available > 0.0 and entry is not None and stop is not None else None
    reward = (abs(target - entry) / atr) if atr_available > 0.0 and entry is not None and target is not None else None
    rr_ratio = reward / risk if reward is not None and risk is not None and risk > 1e-12 else None

    timeframe_seconds = float(TIMEFRAME_SECONDS.get(timeframe or "", 1))
    anchor_time = parse_timestamp(setup.get("anchor_time"))
    breakout_time = parse_timestamp(setup.get("breakout_time"))
    anchor_age = (
        math.log1p(max(decision_time - anchor_time, 0) / timeframe_seconds)
        if anchor_time is not None and anchor_time <= decision_time
        else 0.0
    )
    breakout_age = (
        math.log1p(max(decision_time - breakout_time, 0) / timeframe_seconds)
        if breakout_time is not None and breakout_time <= decision_time
        else 0.0
    )

    zones = _setup_zones(setup)
    known_zones: List[Dict[str, Any]] = []
    support_edges: List[float] = []
    resistance_edges: List[float] = []
    for zone in zones:
        zone_type = str(zone.get("zone_type", zone.get("type", ""))).strip().upper()
        zone_start = parse_timestamp(zone.get("start_time"))
        zone_end = parse_timestamp(zone.get("end_time"))
        if (zone_start is not None and zone_start > decision_time) or (zone_end is not None and zone_end > decision_time):
            continue
        low = _finite_float(zone.get("low"))
        high = _finite_float(zone.get("high"))
        if low is None or high is None or high < low:
            continue
        if zone_type not in {"SUPPORT", "RESISTANCE"}:
            continue
        known_zones.append(zone)
        zone_mid = (low + high) / 2.0
        if current_price is None or atr_available <= 0.0:
            continue
        distance = abs(zone_mid - current_price) / atr
        if zone_type == "SUPPORT":
            support_edges.append(distance)
        elif zone_type == "RESISTANCE":
            resistance_edges.append(distance)

    return [
        *normalized_levels,
        *masks,
        _clip(risk, 0.0, 100.0),
        _clip(reward, 0.0, 100.0),
        _clip(rr_ratio, 0.0, 100.0),
        _clip(anchor_age, 0.0, 100.0),
        1.0 if anchor_time is not None and anchor_time <= decision_time else 0.0,
        _clip(breakout_age, 0.0, 100.0),
        1.0 if breakout_time is not None and breakout_time <= decision_time else 0.0,
        _clip(sum(1 for zone in known_zones if str(zone.get("zone_type", zone.get("type", ""))).upper() == "SUPPORT"), 0.0, 1000.0),
        _clip(sum(1 for zone in known_zones if str(zone.get("zone_type", zone.get("type", ""))).upper() == "RESISTANCE"), 0.0, 1000.0),
        _clip(min(support_edges), 0.0, 100.0) if support_edges else 0.0,
        1.0 if support_edges else 0.0,
        _clip(min(resistance_edges), 0.0, 100.0) if resistance_edges else 0.0,
        1.0 if resistance_edges else 0.0,
    ]


def _pattern_event_features(
    patterns: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    relevance: Mapping[str, Any],
    decision_time: int,
) -> List[float]:
    category_counts = {int(category_id): 0 for category_id in PATTERN_CATEGORY_ID_TO_NAME}
    pattern_hash = [0.0] * PATTERN_HASH_BUCKETS
    event_hash = [0.0] * EVENT_HASH_BUCKETS
    relevance_scores: List[float] = []
    pattern_ages: List[int] = []
    event_ages: List[int] = []

    for pattern in patterns:
        pattern_id = str(pattern.get("pattern_id", "")).strip()
        if len(pattern_id) != _PATTERN_ID_LENGTH or not pattern_id.isdigit():
            continue
        category_id = int(pattern_id[0])
        if category_id in category_counts:
            category_counts[category_id] += 1
        bucket = _stable_hash("PATTERN:" + pattern_id) % PATTERN_HASH_BUCKETS
        pattern_hash[bucket] = 1.0
        score = _finite_float(pattern.get("relevance_score"))
        if score is None:
            score = _finite_float(pattern.get("score"))
        if score is not None:
            relevance_scores.append(_clip(score, 0.0, 1.0))
        recognized_at = parse_timestamp(pattern.get("recognized_at"))
        if recognized_at is not None and recognized_at <= decision_time:
            pattern_ages.append(decision_time - recognized_at)

    for event in events:
        event_type = str(event.get("event_type", "UNKNOWN")).strip().upper() or "UNKNOWN"
        bucket = _stable_hash("EVENT:" + event_type) % EVENT_HASH_BUCKETS
        event_hash[bucket] = 1.0
        recognized_at = parse_timestamp(event.get("recognized_at"))
        if recognized_at is not None and recognized_at <= decision_time:
            event_ages.append(decision_time - recognized_at)

    result: List[float] = []
    result.extend(_clip(math.log1p(category_counts[key]), 0.0, 20.0) for key in sorted(category_counts))
    result.extend(pattern_hash)
    result.extend(event_hash)
    result.extend(
        (
            _clip(math.log1p(len(patterns)), 0.0, 20.0),
            _clip(math.log1p(len(events)), 0.0, 20.0),
            _clip(sum(relevance_scores) / len(relevance_scores), 0.0, 1.0) if relevance_scores else 0.0,
            _clip(max(relevance_scores), 0.0, 1.0) if relevance_scores else 0.0,
            _clip(math.log1p(min(pattern_ages) / 86400.0), 0.0, 30.0) if pattern_ages else 0.0,
            _clip(math.log1p(min(event_ages) / 86400.0), 0.0, 30.0) if event_ages else 0.0,
        )
    )
    return result


def _build_setup_features(
    setup: Mapping[str, Any],
    *,
    bundle: Optional[Mapping[str, Any]],
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    point_in_time_candles_by_setup: Optional[Mapping[str, Any]],
    feature_functions: Mapping[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    setup_id = _setup_identifier(setup)
    decision_time = _setup_decision_time(setup)
    if decision_time is None:
        raise DatasetValidationError(f"Setup {setup_id} has no valid decision_time.")
    entry_time = _setup_entry_time(setup)
    if entry_time is not None and decision_time > entry_time:
        raise DatasetValidationError(
            f"Setup {setup_id} has a decision_time after its entry_time."
        )

    point_in_time_candles = _timeframe_candles_for_setup(
        setup_id,
        setup,
        candles_by_timeframe,
        point_in_time_candles_by_setup,
        decision_time,
    )
    market_state, market_metadata = _market_state_feature_block(
        point_in_time_candles,
        decision_time,
        feature_functions,
    )
    patterns, events = _memory_for_setup(bundle, setup_id, decision_time)
    relevance = _relevance_for_setup(bundle, setup_id, decision_time)
    patterns, events = _merge_known_context(patterns, events, relevance, decision_time)

    feature_values = [
        *market_state,
        *_direction_and_timeframe_features(setup),
        *_setup_level_features(
            setup,
            point_in_time_candles,
            decision_time,
            feature_functions,
        ),
        *_pattern_event_features(patterns, events, relevance, decision_time),
    ]

    availability = market_metadata.get("timeframes", {})
    for timeframe in SUPPORTED_TIMEFRAMES:
        info = availability.get(timeframe, {}) if isinstance(availability, Mapping) else {}
        feature_values.append(1.0 if info.get("available") else 0.0)
    for timeframe in SUPPORTED_TIMEFRAMES:
        info = availability.get(timeframe, {}) if isinstance(availability, Mapping) else {}
        count = _finite_float(info.get("closed_candle_count")) or 0.0
        lookback = max(_finite_float(info.get("configured_lookback")) or 1.0, 1.0)
        feature_values.append(_clip(count / lookback, 0.0, 1.0))

    array = np.asarray([_clip(value) for value in feature_values], dtype=np.float32)
    if array.shape != (LEGACY_FEATURE_COUNT,):
        raise DatasetValidationError(
            f"Setup {setup_id} produced {array.size} features; expected {LEGACY_FEATURE_COUNT}."
        )
    if not np.all(np.isfinite(array)):
        raise DatasetValidationError(f"Setup {setup_id} contains non-finite features.")

    metadata = {
        "id": setup_id,
        "decision_time": decision_time,
        "entry_time": entry_time,
        "setup_timeframe": _normalize_timeframe(setup.get("setup_timeframe")),
        "entry_timeframe": _normalize_timeframe(setup.get("entry_timeframe")),
        "feature_candle_counts": {
            timeframe: int(
                availability.get(timeframe, {}).get("closed_candle_count", 0)
            )
            for timeframe in SUPPORTED_TIMEFRAMES
        },
        "known_pattern_count": len(patterns),
        "known_event_count": len(events),
    }
    return array, metadata



# ============================================================================
# LABEL ALIGNMENT
# ============================================================================

def _label_outcome_name(value: Any) -> Optional[str]:
    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        number = _finite_float(value)

        if number == OUTCOME_TP_FIRST:
            return "TP"

        if number == OUTCOME_SL_FIRST:
            return "SL"

        return None

    text = str(value or "").strip().upper()
    text = text.replace("-", "_").replace(" ", "_")

    if text in {"TP", "TP_FIRST", "TP_BEFORE_SL", "WIN", "WON", "1"}:
        return "TP"

    if text in {"SL", "SL_FIRST", "SL_BEFORE_TP", "LOSS", "LOSING", "0"}:
        return "SL"

    return None


def _labels_from_inputs(
    setups: Sequence[Mapping[str, Any]],
    *,
    bundle: Optional[Mapping[str, Any]],
    identity: Optional[Mapping[str, str]],
    explicit_labels: Optional[Sequence[Mapping[str, Any]]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build labels from authoritative setup_results using one ID and end_time."""

    if explicit_labels is not None:
        source_records = explicit_labels
        source_name = "EXPLICIT_LABELS"

    elif isinstance(bundle, Mapping) and "setup_results" in bundle:
        source_records = bundle.get("setup_results") or []
        source_name = "SETUP_RESULTS"

    elif isinstance(bundle, Mapping) and "setup_labels" in bundle:
        source_records = bundle.get("setup_labels") or []
        source_name = "SETUP_LABELS"

    else:
        source_records = setups
        source_name = "SETUP_RECORDS"

    if (
        isinstance(source_records, (str, bytes))
        or not isinstance(source_records, Sequence)
    ):
        raise DatasetValidationError(
            "Setup result records must be a sequence."
        )

    result: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    seen: Dict[str, Dict[str, Any]] = {}

    for index, source in enumerate(source_records):

        if not isinstance(source, Mapping):
            excluded.append({
                "index": index,
                "status": "INVALID",
                "reason": "Setup result must be a mapping.",
            })
            continue

        try:
            setup_id = _setup_identifier(source)
        except DatasetValidationError as error:
            excluded.append({
                "index": index,
                "status": "INVALID",
                "reason": str(error),
            })
            continue

        raw_outcome = source.get("actual_outcome")

        if raw_outcome is None:
            raw_outcome = source.get("result", source.get("outcome_name"))

        outcome_name = _label_outcome_name(raw_outcome)

        if outcome_name is None:
            excluded.append({
                "id": setup_id,
                "status": "UNLABELLED",
                "reason": "Only TP and SL results are eligible for supervised training.",
            })
            continue

        entry_time = _setup_entry_time(source)
        end_time = parse_timestamp(source.get("end_time"))

        if (
            entry_time is None
            or end_time is None
            or end_time < entry_time
        ):
            excluded.append({
                "id": setup_id,
                "status": "INVALID",
                "reason": "A valid entry_time and end_time are required.",
            })
            continue

        if source.get("training_eligible") is False:
            excluded.append({
                "id": setup_id,
                "status": "NOT_ELIGIBLE",
                "reason": "The source record is not marked as training eligible.",
            })
            continue

        label_identity: Dict[str, str] = {}

        if identity is not None:
            nested = source.get("identity")
            nested_identity = nested if isinstance(nested, Mapping) else {}

            for field_name in _IDENTITY_FIELDS:
                supplied = source.get(
                    field_name,
                    nested_identity.get(field_name),
                )

                if supplied is not None:
                    normalized = (
                        str(supplied).strip().upper()
                        if field_name == "market"
                        else str(supplied).strip()
                    )

                    if normalized != identity[field_name]:
                        raise DatasetValidationError(
                            f"Setup {setup_id} has a conflicting {field_name}."
                        )

                label_identity[field_name] = identity[field_name]

        numeric_label = (
            OUTCOME_TP_FIRST
            if outcome_name == "TP"
            else OUTCOME_SL_FIRST
        )

        
        label = {
            **label_identity,
            "id": int(setup_id),
            "entry_time": entry_time,
            "end_time": end_time,
            "outcome_known_at": end_time,
            "actual_outcome": int(numeric_label),
            "outcome_name": outcome_name,
            "label_target": DATASET_TARGET,
            "label_source": str(source.get("label_source") or source_name),
        }


        previous = seen.get(setup_id)

        if previous is not None:
            if (
                previous.get("actual_outcome") != label.get("actual_outcome")
                or previous.get("entry_time") != label.get("entry_time")
                or previous.get("end_time") != label.get("end_time")
            ):
                raise DatasetValidationError(
                    f"Conflicting result records were supplied for id {setup_id}."
                )

            continue

        seen[setup_id] = label
        result.append(label)

    report = {
        "source": source_name,
        "candidate_setup_count": len(source_records),
        "label_count": len(result),
        "excluded_count": len(excluded),
        "excluded": excluded,
    }

    return result, report


def _label_key(label: Mapping[str, Any]) -> str:
    return _setup_identifier(label)


def _align_label(
    setup: Mapping[str, Any],
    labels_by_id: Mapping[str, Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:

    label = labels_by_id.get(_setup_identifier(setup))

    return dict(label) if label is not None else None

    
# ============================================================================
# CHRONOLOGICAL DATASET SPLITTING
# ============================================================================

def _validate_split_fractions(fractions: Sequence[float]) -> Tuple[float, float, float]:
    if not isinstance(fractions, Sequence) or len(fractions) != 3:
        raise DatasetValidationError("split_fractions must contain train, validation and test fractions.")
    values = tuple(_finite_float(value) for value in fractions)
    if any(value is None or value <= 0.0 for value in values):
        raise DatasetValidationError("All split fractions must be finite and positive.")
    total = sum(float(value) for value in values if value is not None)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise DatasetValidationError("split_fractions must sum to one.")
    normalized = tuple(float(value) for value in values)
    return normalized[0], normalized[1], normalized[2]


def _chronological_purged_split(
    metadata: Sequence[Mapping[str, Any]],
    fractions: Sequence[float],
) -> Dict[str, Any]:
    count = len(metadata)
    train_fraction, validation_fraction, test_fraction = _validate_split_fractions(fractions)
    ordered = sorted(
        range(count),
        key=lambda index: (
            int(metadata[index].get("decision_time", 0)),
            str(metadata[index].get("id", "")),
        ),
    )
    if count < 3:
        return {
            "mode": "CHRONOLOGICAL_PURGED",
            "train_indices": ordered,
            "validation_indices": [],
            "test_indices": [],
            "purged_train_count": 0,
            "purged_validation_count": 0,
            "warnings": ["At least three labelled examples are required for chronological train/validation/test splits."],
        }

    train_end = max(1, min(count - 2, int(math.floor(count * train_fraction))))
    validation_end = max(train_end + 1, min(count - 1, int(math.floor(count * (train_fraction + validation_fraction)))))
    train_candidates = ordered[:train_end]
    validation_candidates = ordered[train_end:validation_end]
    test_indices = ordered[validation_end:]
    validation_start = int(metadata[validation_candidates[0]]["decision_time"])
    test_start = int(metadata[test_indices[0]]["decision_time"])


    train_indices = [
        index
        for index in train_candidates
        if (end_time := parse_timestamp(metadata[index].get("end_time"))) is not None
        and end_time < validation_start
    ]

    validation_indices = [
        index
        for index in validation_candidates
        if (end_time := parse_timestamp(metadata[index].get("end_time"))) is not None
        and end_time < test_start
    ]

    warnings: List[str] = []
    if not train_indices:
        warnings.append("The chronological purge removed every training example.")
    if not validation_indices:
        warnings.append("The chronological purge removed every validation example.")
    if not test_indices:
        warnings.append("The test split is empty.")

    return {
        "mode": "CHRONOLOGICAL_PURGED",
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "test_indices": test_indices,
        "purged_train_count": len(train_candidates) - len(train_indices),
        "purged_validation_count": len(validation_candidates) - len(validation_indices),
        "boundary_times": {
            "validation_start": validation_start,
            "test_start": test_start,
        },
        "warnings": warnings,
    }


# ============================================================================
# DATASET CONSTRUCTION
# ============================================================================

def _extract_bundle_parts(
    data_bundle: Optional[Mapping[str, Any]],
    setups: Optional[Sequence[Any]],
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]],
    market: Optional[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Any]], Optional[Dict[str, Any]], Optional[str]]:
    if data_bundle is not None and not isinstance(data_bundle, Mapping):
        raise DatasetValidationError("data_bundle must be a mapping.")

    bundle = dict(data_bundle) if isinstance(data_bundle, Mapping) else None
    if bundle is not None:
        learning = bundle.get("learning_setups", {})
        if setups is None and isinstance(learning, Mapping):
            normalized = learning.get("normalized", [])
            if isinstance(normalized, Sequence) and not isinstance(normalized, (str, bytes)):
                setups = normalized
        input_records = bundle.get("setup_input_records")
        setup_records: List[Dict[str, Any]] = []
        if isinstance(input_records, Mapping):
            for key, record in input_records.items():
                if isinstance(record, Mapping):
                    normalized_record = dict(record)
                    normalized_record.setdefault("id", str(key))
                    setup_records.append(normalized_record)
        if not setup_records and setups is not None:
            setup_records = [_record_dict(item) for item in setups]

        historical = bundle.get("historical_data", {})
        if candles_by_timeframe is None and isinstance(historical, Mapping):
            candles_by_timeframe = historical.get("candles_by_timeframe", {})
        if market is None and bundle.get("market") is not None:
            market = str(bundle.get("market"))
        return (
            setup_records,
            _normalize_candle_map(candles_by_timeframe),
            bundle,
            market,
        )

    if setups is None:
        raise DatasetValidationError("setups or data_bundle must be supplied.")
    if isinstance(setups, (str, bytes)) or not isinstance(setups, Sequence):
        raise DatasetValidationError("setups must be a sequence.")
    setup_records = [_record_dict(item) for item in setups]
    return (
        setup_records,
        _normalize_candle_map(candles_by_timeframe),
        None,
        market,
    )


def build_training_dataset(
    market: Optional[Any] = None,
    setups: Optional[Sequence[Any]] = None,
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
    *,
    data_bundle: Optional[Mapping[str, Any]] = None,
    identity: Optional[Mapping[str, Any]] = None,
    labels: Optional[Sequence[Mapping[str, Any]]] = None,
    relevance_bundle: Optional[Mapping[str, Any]] = None,
    split_fractions: Sequence[float] = DEFAULT_SPLIT_FRACTIONS,
    include_unlabelled_candidates: bool = True,
    require_identity: bool = False,
) -> Dict[str, Any]:
    """Build a chronological supervised dataset for the TP-before-SL target.

    The function accepts either a complete ``engine.data`` bundle or the
    legacy argument shape ``market, setups, candles_by_timeframe``. Only
    finalized, validated TP-first and SL-first trades become supervised
    examples. Open, ambiguous and unlabelled setups may be returned as
    inference candidates, but never enter the target arrays.
    """
    if isinstance(market, Mapping) and data_bundle is None:
        data_bundle = market
        market = None

    setup_records, candle_map, bundle, resolved_market = _extract_bundle_parts(
        data_bundle,
        setups,
        candles_by_timeframe,
        str(market) if market is not None else None,
    )
    identity_source = identity if identity is not None else (bundle.get("identity") if bundle else None)
    if identity_source is not None:
        resolved_identity = _normalize_identity(identity_source)
    else:
        resolved_identity = _derive_identity_from_setups(setup_records)
    if require_identity and resolved_identity is None:
        raise DatasetValidationError("A complete customer identity is required for dataset construction.")
    if resolved_identity is not None and resolved_market is not None:
        if str(resolved_market).strip().upper() != resolved_identity["market"].upper():
            raise DatasetValidationError("Dataset market does not match the supplied customer identity.")

    if bundle is not None:
        validation = bundle.get("validation", {})
        if isinstance(validation, Mapping) and validation.get("valid") is False:
            errors = validation.get("errors", [])
            raise DatasetValidationError(
                "The source training bundle is invalid: " + "; ".join(str(item) for item in errors)
            )

    point_in_time_map: Optional[Mapping[str, Any]] = None
    if bundle is not None:
        historical = bundle.get("historical_data", {})
        if isinstance(historical, Mapping):
            candidate = historical.get("point_in_time_candles_by_setup")
            if isinstance(candidate, Mapping):
                point_in_time_map = candidate

    context_bundle = dict(bundle) if bundle is not None else {}
    if isinstance(relevance_bundle, Mapping):
        relevance_map = relevance_bundle.get("by_setup", relevance_bundle.get("relevance_by_setup", {}))
        if isinstance(relevance_map, Mapping):
            context_bundle["relevance_by_setup"] = relevance_map
    if bundle is not None and isinstance(bundle.get("relevance"), Mapping):
        nested_relevance = bundle.get("relevance", {})
        if "relevance_by_setup" not in context_bundle and isinstance(nested_relevance.get("by_setup"), Mapping):
            context_bundle["relevance_by_setup"] = nested_relevance.get("by_setup")

    feature_functions = _load_feature_functions()
    normalized_setups: List[Dict[str, Any]] = []
    feature_by_setup: Dict[str, np.ndarray] = {}
    metadata_by_setup: Dict[str, Dict[str, Any]] = {}
    excluded_setups: List[Dict[str, Any]] = []

    setup_records_by_id: Dict[str, Dict[str, Any]] = {}
    for raw_setup in setup_records:
        try:
            setup_id = _setup_identifier(raw_setup)
        except DatasetValidationError as error:
            excluded_setups.append({"status": "INVALID", "reason": str(error)})
            continue
        if setup_id in setup_records_by_id:
            excluded_setups.append(
                {"setup_id": setup_id, "status": "DUPLICATE", "reason": "Duplicate setup_id was ignored."}
            )
            continue
        setup_records_by_id[setup_id] = raw_setup
        setup_errors = raw_setup.get("validation_errors", [])
        if isinstance(setup_errors, Sequence) and not isinstance(setup_errors, (str, bytes)) and setup_errors:
            excluded_setups.append(
                {"setup_id": setup_id, "status": "INVALID", "reason": "; ".join(str(item) for item in setup_errors)}
            )
            continue
        try:
            feature_vector, sample_metadata = _build_setup_features(
                raw_setup,
                bundle=context_bundle,
                candles_by_timeframe=candle_map,
                point_in_time_candles_by_setup=point_in_time_map,
                feature_functions=feature_functions,
            )
        except (DatasetError, TypeError, ValueError, KeyError) as error:
            excluded_setups.append(
                {"setup_id": setup_id, "status": "FEATURE_ERROR", "reason": str(error)}
            )
            continue
        feature_by_setup[setup_id] = feature_vector
        metadata_by_setup[setup_id] = sample_metadata
        normalized_setups.append(raw_setup)

    label_records, label_report = _labels_from_inputs(
        normalized_setups,
        bundle=bundle,
        identity=resolved_identity,
        explicit_labels=labels,
    )
    labels_by_id: Dict[str, Dict[str, Any]] = {}

    for label in label_records:

        if resolved_identity is not None and not _identity_matches(
            label,
            resolved_identity,
        ):
            raise DatasetValidationError(
                "A generated label belongs to another customer identity."
            )

        key = _label_key(label)
        existing = labels_by_id.get(key)

        if existing is not None and (
            existing.get("actual_outcome") != label.get("actual_outcome")
            or existing.get("entry_time") != label.get("entry_time")
            or existing.get("end_time") != label.get("end_time")
        ):
            raise DatasetValidationError(
                f"Conflicting labels were supplied for id {key}."
            )

        labels_by_id[key] = dict(label)

    training_features: List[np.ndarray] = []
    training_targets: List[int] = []
    sample_metadata: List[Dict[str, Any]] = []
    label_metadata: List[Dict[str, Any]] = []
    used_labels: set[Tuple[str, str]] = set()
    unlabelled_candidates: List[Dict[str, Any]] = []

    for setup_id, setup in setup_records_by_id.items():
        feature_vector = feature_by_setup.get(setup_id)
        if feature_vector is None:
            continue
        metadata = metadata_by_setup[setup_id]
        label = _align_label(setup, labels_by_id)
        if label is None:
            if include_unlabelled_candidates:
                unlabelled_candidates.append(
                    {
                        **metadata,
                        "setup_id": setup_id,
                        "status": str(setup.get("outcome_status", "UNLABELLED")).upper(),
                        "training_eligible": False,
                        "target": None,
                    }
                )
            continue

        entry_time = parse_timestamp(label.get("entry_time"))
        end_time = parse_timestamp(label.get("end_time"))
        decision_time = parse_timestamp(metadata.get("decision_time"))
        outcome = label.get("actual_outcome")
        if (
            entry_time is None
            or end_time is None
            or end_time < entry_time
            or decision_time is None
            or decision_time > entry_time
            or outcome not in (OUTCOME_SL_FIRST, OUTCOME_TP_FIRST)
        ):
            excluded_setups.append(
                {
                    "setup_id": setup_id,
                    "trade_id": label.get("trade_id"),
                    "status": "INVALID_LABEL_ALIGNMENT",
                    "reason": "Label timestamps or binary outcome violate the dataset contract.",
                }
            )
            continue

        if label.get("training_eligible") is False:
            continue

        training_features.append(feature_vector)
        training_targets.append(int(outcome))
        sample_metadata.append(
            {
                **metadata,
                "end_time": end_time,
            }
        )
        exit_time = end_time
        outcome_known_at = end_time
        label_metadata.append(
            {
                "label_id": label.get("label_id"),
                "trade_id": str(label.get("trade_id")),
                "setup_id": str(label.get("setup_id")),               
                "entry_time": entry_time,
                "end_time": end_time,
                "exit_time": exit_time,
                "outcome_known_at": outcome_known_at,
                "actual_outcome": int(outcome),
                "label_target": DATASET_TARGET,
                "label_source": label.get("label_source"),
            }
        )
        used_labels.add(_label_key(label))

    if not training_features:
        feature_matrix = np.empty((0, LEGACY_FEATURE_COUNT), dtype=np.float32)
        target_array = np.empty((0,), dtype=np.int64)
    else:
        feature_matrix = np.vstack(training_features).astype(np.float32, copy=False)
        target_array = np.asarray(training_targets, dtype=np.int64)

    split = _chronological_purged_split(sample_metadata, split_fractions)
    target_counts = {
        "SL_FIRST": int(np.sum(target_array == OUTCOME_SL_FIRST)),
        "TP_FIRST": int(np.sum(target_array == OUTCOME_TP_FIRST)),
    }
    decision_times = [int(item["decision_time"]) for item in sample_metadata]
    known_times = [int(item["outcome_known_at"]) for item in label_metadata]
    feature_schema_hash = hashlib.sha256(
        "\n".join(LEGACY_FEATURE_NAMES).encode("utf-8")
    ).hexdigest()
    dataset_payload = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "feature_schema_hash": feature_schema_hash,
        "identity": resolved_identity,
        "market": resolved_market,
        "sample_keys": [
            [item.get("trade_id"), item.get("setup_id"), item.get("decision_time")]
            for item in sample_metadata
        ],
        "targets": target_array.tolist(),
    }
    dataset_id = hashlib.sha256(
        json.dumps(dataset_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()[:24]

    warnings = list(split.get("warnings", []))
    if resolved_identity is None:
        warnings.append(
            "The input was not accompanied by a complete customer identity. The caller must ensure the setups were already isolated."
        )
    if not len(training_features):
        warnings.append("No finalized TP-first or SL-first trades were eligible for supervised training.")
    if target_counts["SL_FIRST"] == 0 or target_counts["TP_FIRST"] == 0:
        warnings.append("The labelled dataset contains only one outcome class.")
    if len(training_features) < 20:
        warnings.append("The labelled sample count is small; validation metrics will have high uncertainty.")

    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "target": DATASET_TARGET,
        "target_mapping": {"SL_FIRST": OUTCOME_SL_FIRST, "TP_FIRST": OUTCOME_TP_FIRST},
        "identity": resolved_identity,
        "market": resolved_market,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "features": feature_matrix,
        "targets": target_array,
        "labels": target_array.copy(),
        "feature_names": list(LEGACY_FEATURE_NAMES),
        "feature_schema": {
            "version": FEATURE_SCHEMA_VERSION,
            "feature_count": LEGACY_FEATURE_COUNT,
            "feature_names": list(LEGACY_FEATURE_NAMES),
            "sha256": feature_schema_hash,
            "categorical_pattern_encoding": "STABLE_HASH_BUCKETS_AND_CATEGORY_ONE_HOT",
        },
        "sample_metadata": sample_metadata,
        "label_metadata": label_metadata,
        "candidate_metadata": unlabelled_candidates,
        "candidate_features": np.vstack(
            [feature_by_setup[str(item["setup_id"])] for item in unlabelled_candidates]
        ).astype(np.float32, copy=False) if unlabelled_candidates else np.empty((0, LEGACY_FEATURE_COUNT), dtype=np.float32),
        "candidate_feature_metadata": list(unlabelled_candidates),
        "all_setup_features": np.vstack(
            [feature_by_setup[key] for key in metadata_by_setup]
        ).astype(np.float32, copy=False) if metadata_by_setup else np.empty((0, LEGACY_FEATURE_COUNT), dtype=np.float32),
        "all_setup_feature_metadata": [metadata_by_setup[key] for key in metadata_by_setup],
        "splits": split,
        "stats": {
            "setup_count": len(setup_records_by_id),
            "feature_ready_setup_count": len(feature_by_setup),
            "labelled_example_count": int(len(training_features)),
            "unlabelled_candidate_count": len(unlabelled_candidates),
            "excluded_setup_count": len(excluded_setups),
            "label_count": len(label_records),
            "used_label_count": len(used_labels),
            "target_counts": target_counts,
            "feature_count": LEGACY_FEATURE_COUNT,
            "decision_time_range": {
                "start": min(decision_times) if decision_times else None,
                "end": max(decision_times) if decision_times else None,
            },
            "outcome_known_time_range": {
                "start": min(known_times) if known_times else None,
                "end": max(known_times) if known_times else None,
            },
            "split_counts": {
                "train": len(split.get("train_indices", [])),
                "validation": len(split.get("validation_indices", [])),
                "test": len(split.get("test_indices", [])),
            },
            "purged_train_count": int(split.get("purged_train_count", 0)),
            "purged_validation_count": int(split.get("purged_validation_count", 0)),
        },
        "label_report": label_report,
        "excluded_setups": excluded_setups,
        "warnings": warnings,
        "model_target_schema": "TP_BEFORE_SL_BINARY",
        "legacy_multitask_model_compatible": False,
        "requires_model_update": True,
    }


# ============================================================================
# UNLABELLED NO-TRADE CANDIDATES
# ============================================================================

def make_negative_times(
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
    *,
    market: Optional[str] = None,
    setups: Optional[Sequence[Any]] = None,
    timeframe: Optional[str] = None,
    sample_every: int = DEFAULT_NEGATIVE_SAMPLE_EVERY,
    exclusion_seconds: int = DEFAULT_NEGATIVE_EXCLUSION_SECONDS,
    start_time: Any = None,
    end_time: Any = None,
) -> List[Dict[str, Any]]:
    """Create deterministic unlabelled no-trade decision timestamps.

    These records are market-only candidate contexts and are not added to
    supervised action or TP-before-SL target arrays.
    """
    step = _finite_int(sample_every)
    exclusion = _finite_int(exclusion_seconds)
    if step is None or step <= 0:
        raise DatasetValidationError("sample_every must be a positive integer.")
    if exclusion is None or exclusion < 0:
        raise DatasetValidationError("exclusion_seconds must be a non-negative integer.")

    candle_map = _normalize_candle_map(candles_by_timeframe)
    selected_timeframe = _normalize_timeframe(timeframe)
    if selected_timeframe is None:
        available = [
            item for item in SUPPORTED_TIMEFRAMES if candle_map.get(item)
        ]
        if not available:
            return []
        selected_timeframe = min(available, key=lambda item: TIMEFRAME_SECONDS[item])

    begin = parse_timestamp(start_time)
    end = parse_timestamp(end_time)
    positive_times: List[int] = []
    active_intervals: List[Tuple[int, int]] = []
    for item in setups or ():
        record = _record_dict(item)
        entry = _setup_entry_time(record)
        if entry is not None:
            positive_times.append(entry)
        end_time = parse_timestamp(record.get("end_time"))
        if entry is not None and end_time is not None and end_time >= entry:
            active_intervals.append((entry, end_time))

    duration = int(TIMEFRAME_SECONDS[selected_timeframe])
    candles = candle_map.get(selected_timeframe, [])
    output: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for index in range(0, len(candles), step):
        candle_time = _normalize_candle_time(candles[index])
        if candle_time is None:
            continue
        decision_time = candle_time + duration
        if begin is not None and decision_time < begin:
            continue
        if end is not None and decision_time > end:
            continue
        if decision_time in seen:
            continue
        seen.add(decision_time)
        if any(abs(decision_time - positive_time) <= exclusion for positive_time in positive_times):
            continue
        if any(start <= decision_time <= stop for start, stop in active_intervals):
            continue
        output.append(
            {
                "market": str(market).strip().upper() if market else None,
                "timeframe": selected_timeframe,
                "decision_time": decision_time,
                "source_candle_time": candle_time,
                "sample_type": "UNLABELLED_NO_TRADE_CONTEXT",
                "target": None,
                "training_eligible": False,
                "exclusion_window_seconds": exclusion,
            }
        )

    return output


# ============================================================================
# DATASET VALIDATION AND EXPORT
# ============================================================================

def validate_training_dataset(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate feature/target dimensions, finite values and target semantics."""
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(dataset, Mapping):
        return {"valid": False, "errors": ["Dataset must be a mapping."], "warnings": []}

    features = np.asarray(dataset.get("features", []), dtype=np.float32)
    targets = np.asarray(dataset.get("targets", []), dtype=np.int64).reshape(-1)
    if features.ndim != 2:
        errors.append("features must be a two-dimensional matrix.")
    else:
        if features.shape[1] != len(dataset.get("feature_names", [])):
            errors.append("Feature matrix width does not match feature_names.")
        if features.shape[0] != targets.shape[0]:
            errors.append("Feature row count does not match target count.")
        if not np.all(np.isfinite(features)):
            errors.append("Feature matrix contains NaN or infinity.")
    if targets.size and not np.all(np.isin(targets, (OUTCOME_SL_FIRST, OUTCOME_TP_FIRST))):
        errors.append("Targets must contain only SL_FIRST=0 or TP_FIRST=1.")
    if targets.size == 0:
        stats = dataset.get("stats", {})
        stats = stats if isinstance(stats, Mapping) else {}

        errors.append(
            "No supervised TP-before-SL examples are available. "
            f"Setups={stats.get('setup_count', 0)}, "
            f"feature_ready={stats.get('feature_ready_setup_count', 0)}, "
            f"labelled={stats.get('labelled_example_count', 0)}, "
            f"unlabelled={stats.get('unlabelled_candidate_count', 0)}, "
            f"excluded={stats.get('excluded_setup_count', 0)}."
        )
    if dataset.get("target") != DATASET_TARGET:
        errors.append("Dataset target must be TP_BEFORE_SL.")
    metadata = dataset.get("sample_metadata", [])
    label_metadata = dataset.get("label_metadata", [])
    if len(metadata) != targets.shape[0] or len(label_metadata) != targets.shape[0]:
        errors.append("Sample and label metadata must align one-to-one with target rows.")
    for index, item in enumerate(label_metadata):
        if not isinstance(item, Mapping):
            errors.append(f"Label metadata row {index} is not a mapping.")
            continue
        entry = parse_timestamp(item.get("entry_time"))
        end_time = parse_timestamp(item.get("end_time"))
        known_at = parse_timestamp(item.get("outcome_known_at", end_time))
        decision = (
            parse_timestamp(metadata[index].get("decision_time"))
            if index < len(metadata)
            else None
        )

        if entry is None or end_time is None or known_at is None or decision is None:
            errors.append(f"Label metadata row {index} has missing timestamps.")
            continue

        if end_time < entry or known_at != end_time or decision > entry:
            errors.append(f"Label metadata row {index} violates chronology.")
            
        if item.get("actual_outcome") not in (OUTCOME_SL_FIRST, OUTCOME_TP_FIRST):
            errors.append(f"Label metadata row {index} has an invalid binary target.")

    split = dataset.get("splits", {})
    if isinstance(split, Mapping):
        all_indices: List[int] = []
        for name in ("train_indices", "validation_indices", "test_indices"):
            values = split.get(name, [])
            if not isinstance(values, Sequence):
                errors.append(f"splits.{name} must be a sequence.")
                continue
            for value in values:
                index = _finite_int(value)
                if index is None or index < 0 or index >= targets.shape[0]:
                    errors.append(f"splits.{name} contains an invalid index.")
                else:
                    all_indices.append(index)
        if len(all_indices) != len(set(all_indices)):
            errors.append("Chronological split indices overlap.")

    if targets.size == 0:
        warnings.append("No supervised examples are available.")
    unique_targets = set(int(item) for item in targets.tolist())
    if targets.size and len(unique_targets) < 2:
        warnings.append("Only one outcome class is present.")

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "sample_count": int(targets.shape[0]),
        "feature_count": int(features.shape[1]) if features.ndim == 2 else 0,
        "target_counts": {
            "SL_FIRST": int(np.sum(targets == OUTCOME_SL_FIRST)),
            "TP_FIRST": int(np.sum(targets == OUTCOME_TP_FIRST)),
        },
    }


def dataset_to_serializable(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert NumPy arrays in a dataset to JSON-compatible lists."""
    if not isinstance(dataset, Mapping):
        raise TypeError("dataset must be a mapping.")
    result: Dict[str, Any] = {}
    for key, value in dataset.items():
        if isinstance(value, np.ndarray):
            result[key] = value.tolist()
        elif isinstance(value, Mapping):
            result[key] = dict(value)
        elif isinstance(value, tuple):
            result[key] = list(value)
        else:
            result[key] = value
    return result


# ============================================================================
# AUTONOMOUS MULTI-OUTPUT DATASET
# ============================================================================

# Keep the original binary API available during the staged model migration.
build_legacy_training_dataset = build_training_dataset
_validate_legacy_training_dataset = validate_training_dataset

AUTONOMOUS_DATASET_SCHEMA_VERSION = 5
AUTONOMOUS_HIERARCHICAL_EXECUTION_SCHEMA_VERSION = 1
AUTONOMOUS_DATASET_TARGET = str(MODEL_TARGET_SCHEMA)
AUTONOMOUS_PRICE_TARGET_UNITS = str(PRICE_TARGET_UNITS)
AUTONOMOUS_RAW_PRICE_TARGET_UNITS = "ABSOLUTE_MARKET_PRICE"
AUTONOMOUS_ACTIONS = tuple(str(action) for action in ACTION_CLASSES)
AUTONOMOUS_ACTION_TO_INDEX = {
    str(action): int(index) for action, index in ACTION_TO_INDEX.items()
}
AUTONOMOUS_INDEX_TO_ACTION = {
    int(index): str(action) for index, action in INDEX_TO_ACTION.items()
}
AUTONOMOUS_PRICE_FIELDS = tuple(str(field) for field in PRICE_TARGET_FIELDS)
AUTONOMOUS_OUTCOME_UNKNOWN = int(SETTINGS_AUTONOMOUS_OUTCOME_UNKNOWN)

if AUTONOMOUS_ACTIONS != ("BUY", "SELL"):
    raise RuntimeError("Autonomous dataset actions must be BUY and SELL.")
if AUTONOMOUS_ACTION_TO_INDEX != {"BUY": 0, "SELL": 1}:
    raise RuntimeError("Autonomous action indexes must be BUY=0 and SELL=1.")
if AUTONOMOUS_INDEX_TO_ACTION != {0: "BUY", 1: "SELL"}:
    raise RuntimeError("Autonomous inverse action indexes are inconsistent.")


def _load_autonomous_feature_module() -> Any:
    """Load the combined market and Price Action feature engine."""
    failures: List[str] = []
    for module_name in ("engine.features", ".features"):
        try:
            from importlib import import_module
            module = (
                import_module(module_name, package=__package__)
                if module_name.startswith(".")
                else import_module(module_name)
            )
            required = (
                "MARKET_STATE_FEATURE_NAMES",
                "MARKET_STATE_FEATURE_SIZE",
                "PRICE_ACTION_SCHEMA_VERSION",
                "PRICE_ACTION_STATE_FEATURE_SIZE",
                "COMBINED_MARKET_FEATURE_SCHEMA_KIND",
                "COMBINED_MARKET_FEATURE_SCHEMA_VERSION",
                "COMBINED_MARKET_STATE_FEATURE_NAMES",
                "COMBINED_MARKET_STATE_FEATURE_SIZE",
                "prepare_market_history",
                "combined_market_state_at",
                "combined_market_state_metadata_at",
                "market_state_metadata_at",
                "current_price_at",
                "atr_at",
            )
            missing = [name for name in required if not hasattr(module, name)]
            if missing:
                failures.append(f"{module_name} is missing {', '.join(missing)}")
                continue
            return module
        except Exception as error:
            failures.append(f"{module_name}: {error}")
    raise DatasetDependencyError(
        "The autonomous combined feature engine is unavailable: " + "; ".join(failures)
    )


AUTONOMOUS_FEATURE_SCHEMA_KIND = "MARKET_PRICE_ACTION_POINT_IN_TIME"

try:
    _autonomous_feature_schema = _load_autonomous_feature_module()
    AUTONOMOUS_FEATURE_NAMES = tuple(
        str(item)
        for item in _autonomous_feature_schema.COMBINED_MARKET_STATE_FEATURE_NAMES
    )
    AUTONOMOUS_FEATURE_SCHEMA_VERSION = int(
        _autonomous_feature_schema.COMBINED_MARKET_FEATURE_SCHEMA_VERSION
    )
    runtime_feature_kind = str(
        _autonomous_feature_schema.COMBINED_MARKET_FEATURE_SCHEMA_KIND
    ).strip().upper()
    if runtime_feature_kind != AUTONOMOUS_FEATURE_SCHEMA_KIND:
        raise DatasetDependencyError(
            "The feature engine must expose the market and Price Action-only schema."
        )
except DatasetDependencyError:
    AUTONOMOUS_FEATURE_NAMES = tuple()
    AUTONOMOUS_FEATURE_SCHEMA_VERSION = 0

AUTONOMOUS_FEATURE_COUNT = len(AUTONOMOUS_FEATURE_NAMES)
if AUTONOMOUS_FEATURE_NAMES:
    FEATURE_NAMES = AUTONOMOUS_FEATURE_NAMES
    FEATURE_COUNT = AUTONOMOUS_FEATURE_COUNT


def _load_autonomous_label_module() -> Any:
    """Load the multi-output label module required by autonomous samples."""
    failures: List[str] = []
    for module_name in ("engine.labels", ".labels"):
        try:
            from importlib import import_module
            module = (
                import_module(module_name, package=__package__)
                if module_name.startswith(".")
                else import_module(module_name)
            )
            required = (
                "AUTONOMOUS_TARGET_SCHEMA",
                "AUTONOMOUS_ACTION_CLASSES",
                "AUTONOMOUS_ACTION_TO_INDEX",
                "build_autonomous_labels_from_bundle",
                "validate_autonomous_label_collection",
            )
            missing = [name for name in required if not hasattr(module, name)]
            if missing:
                failures.append(f"{module_name} is missing {', '.join(missing)}")
                continue
            return module
        except Exception as error:
            failures.append(f"{module_name}: {error}")
    raise DatasetDependencyError(
        "The autonomous label engine is unavailable: " + "; ".join(failures)
    )


def _autonomous_identity_payload(value: Any) -> Dict[str, str]:
    """Normalize a complete customer identity without accepting partial scope."""
    if value is not None and not isinstance(value, Mapping):
        converter = getattr(value, "as_dict", None)
        if callable(converter):
            value = converter()
        else:
            try:
                value = {field_name: getattr(value, field_name) for field_name in _IDENTITY_FIELDS}
            except Exception as error:
                raise DatasetValidationError(
                    "identity must be a complete mapping or ClientIdentity."
                ) from error
    normalized = _normalize_identity(value)
    if normalized is None:
        raise DatasetValidationError(
            "Autonomous training requires user_id, market, strategy_id and tradingbot_id."
        )
    return normalized


def _autonomous_candle_signature(candle: Any) -> Tuple[Any, ...]:
    """Return OHLCV values used to detect conflicting duplicate bars."""
    return tuple(
        _get_value(candle, name)
        for name in ("open", "high", "low", "close", "volume", "tick_volume")
    )


def _normalize_autonomous_candle_map(candles_by_timeframe: Any) -> Dict[str, List[Any]]:
    """Normalize histories, deduplicate identical bars and reject conflicts."""
    normalized = _normalize_candle_map(candles_by_timeframe)
    result: Dict[str, List[Any]] = {}
    for timeframe in SUPPORTED_TIMEFRAMES:
        # _normalize_candle_map() already sorts candles chronologically.
        ordered = normalized.get(timeframe, [])
        unique: List[Any] = []
        last_time: Optional[int] = None
        last_signature: Optional[Tuple[Any, ...]] = None
        for candle in ordered:
            candle_time = _normalize_candle_time(candle)
            if candle_time is None:
                continue
            signature = _autonomous_candle_signature(candle)
            if last_time is not None and candle_time == last_time:
                if signature != last_signature:
                    raise DatasetValidationError(
                        f"Conflicting duplicate {timeframe} candles exist at timestamp {candle_time}."
                    )
                continue
            unique.append(candle)
            last_time = candle_time
            last_signature = signature
        result[timeframe] = unique
    return result

def _autonomous_timeline_index(
    timeline: Any,
) -> Tuple[Dict[int, Dict[str, Any]], List[int]]:
    """Validate and index the decision timeline in strict chronological order."""
    if not isinstance(timeline, Sequence) or isinstance(timeline, (str, bytes)):
        raise DatasetValidationError("data_bundle.decision_timeline must be a sequence.")
    indexed: Dict[int, Dict[str, Any]] = {}
    ordered_times: List[int] = []
    previous: Optional[int] = None
    for index, point in enumerate(timeline):
        if not isinstance(point, Mapping):
            raise DatasetValidationError(f"Decision timeline row {index} must be a mapping.")
        decision_time = parse_timestamp(point.get("decision_time"))
        if decision_time is None:
            raise DatasetValidationError(f"Decision timeline row {index} has an invalid decision_time.")
        cutoff = parse_timestamp(point.get("feature_cutoff_time", decision_time))
        if cutoff != decision_time:
            raise DatasetValidationError(
                f"Decision timeline row {index} has a feature cutoff different from decision_time."
            )
        if previous is not None and decision_time <= previous:
            raise DatasetValidationError(
                "Decision timeline must be strictly chronological and contain unique timestamps."
            )
        normalized = dict(point)
        normalized["decision_time"] = decision_time
        normalized["feature_cutoff_time"] = decision_time
        indexed[decision_time] = normalized
        ordered_times.append(decision_time)
        previous = decision_time
    return indexed, ordered_times


# ============================================================================
# HIERARCHICAL TIMEFRAME EXECUTION
# ============================================================================

def _autonomous_timeframe_plan(
    bundle: Mapping[str, Any],
    candle_map: Mapping[str, Sequence[Any]],
) -> Dict[str, Any]:
    """Validate the schema-v4 coarse-to-fine plan supplied by engine.data."""
    raw_plan = bundle.get("timeframe_plan")
    if not isinstance(raw_plan, Mapping):
        raise DatasetValidationError(
            "Autonomous dataset construction requires a valid timeframe_plan."
        )

    raw_flow = raw_plan.get("flow", raw_plan.get("timeframes"))
    if (
        not isinstance(raw_flow, Sequence)
        or isinstance(raw_flow, (str, bytes))
        or not 1 <= len(raw_flow) <= 3
    ):
        raise DatasetValidationError(
            "timeframe_plan.flow must contain one to three timeframe values."
        )

    flow: List[str] = []
    for value in raw_flow:
        timeframe = _normalize_timeframe(value)
        if timeframe is None or timeframe not in SUPPORTED_TIMEFRAMES:
            raise DatasetValidationError(
                f"timeframe_plan contains an unsupported timeframe: {value!r}."
            )
        flow.append(timeframe)

    if len(set(flow)) != len(flow):
        raise DatasetValidationError("timeframe_plan.flow contains duplicate timeframes.")

    expected_order = sorted(
        flow,
        key=lambda value: int(TIMEFRAME_SECONDS[value]),
        reverse=True,
    )
    if flow != expected_order:
        raise DatasetValidationError(
            "timeframe_plan.flow must be ordered from largest to smallest."
        )

    setup_timeframe = flow[0]
    entry_timeframe = flow[1] if len(flow) > 1 else setup_timeframe
    precise_timeframe = flow[2] if len(flow) == 3 else None
    effective_entry_timeframe = precise_timeframe or entry_timeframe

    if str(raw_plan.get("setup_timeframe", "")).strip().upper() != setup_timeframe:
        raise DatasetValidationError("timeframe_plan.setup_timeframe does not match its flow.")
    if str(raw_plan.get("entry_timeframe", "")).strip().upper() != entry_timeframe:
        raise DatasetValidationError("timeframe_plan.entry_timeframe does not match its flow.")

    stored_precise = raw_plan.get("precise_timeframe")
    stored_precise = (
        str(stored_precise).strip().upper()
        if stored_precise not in (None, "")
        else None
    )
    if stored_precise != precise_timeframe:
        raise DatasetValidationError("timeframe_plan.precise_timeframe does not match its flow.")

    stored_effective_entry = str(
        raw_plan.get("effective_entry_timeframe", "")
    ).strip().upper()
    if stored_effective_entry != effective_entry_timeframe:
        raise DatasetValidationError(
            "timeframe_plan.effective_entry_timeframe does not match its flow."
        )

    stored_timeframes = raw_plan.get("timeframes")
    configuration_id = str(raw_plan.get("configuration_id", "")).strip()
    if not configuration_id:
        raise DatasetValidationError("timeframe_plan.configuration_id is missing.")

    plan_version = _finite_int(raw_plan.get("version"))
    if plan_version != 1:
        raise DatasetValidationError(
            f"Unsupported or missing timeframe plan version: {plan_version}."
        )
    if raw_plan.get("count") is None or _finite_int(raw_plan.get("count")) != len(flow):
        raise DatasetValidationError("timeframe_plan.count is missing or does not match its flow.")
    if not isinstance(stored_timeframes, Sequence) or isinstance(stored_timeframes, (str, bytes)):
        raise DatasetValidationError("timeframe_plan.timeframes is missing or invalid.")
    if [str(value).strip().upper() for value in stored_timeframes] != flow:
        raise DatasetValidationError("timeframe_plan.timeframes does not match its flow.")

    decision_timeframe = str(bundle.get("decision_timeframe", "")).strip().upper()
    if decision_timeframe != setup_timeframe:
        raise DatasetValidationError(
            "Bundle decision_timeframe must match the largest setup timeframe."
        )

    historical = bundle.get("historical_data", {})
    stored_frames = historical.get("timeframes", []) if isinstance(historical, Mapping) else []
    if isinstance(stored_frames, Sequence) and not isinstance(stored_frames, (str, bytes)):
        normalized_stored_frames = [str(value).strip().upper() for value in stored_frames]
        if normalized_stored_frames != flow:
            raise DatasetValidationError(
                "Historical candle archives do not match timeframe_plan.flow."
            )

    for timeframe in flow:
        if not candle_map.get(timeframe):
            raise DatasetValidationError(
                f"No historical candles are available for planned timeframe {timeframe}."
            )

    return {
        "version": 1,
        "configuration_id": configuration_id,
        "timeframes": list(flow),
        "flow": list(flow),
        "count": len(flow),
        "setup_timeframe": setup_timeframe,
        "entry_timeframe": entry_timeframe,
        "precise_timeframe": precise_timeframe,
        "effective_entry_timeframe": effective_entry_timeframe,
        "source_path": raw_plan.get("source_path"),
    }


def _autonomous_hierarchical_market_view(
    timeline_point: Mapping[str, Any],
    decision_time: int,
    timeframe_plan: Mapping[str, Any],
    candle_map: Mapping[str, Sequence[Any]],
    candle_open_times: Mapping[str, Sequence[int]],
    candle_close_times: Mapping[str, Sequence[int]],
    lookbacks: Mapping[str, Any],
) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
    """Select one setup candle and descend only through its nested child windows."""
    flow = [str(value) for value in timeframe_plan["flow"]]
    setup_timeframe = flow[0]
    windows_data = timeline_point.get("coarse_to_fine_windows")
    if not isinstance(windows_data, Mapping):
        raise DatasetValidationError(
            "Decision timeline point has no coarse_to_fine_windows metadata."
        )
    if str(windows_data.get("plan_id", "")) != str(timeframe_plan["configuration_id"]):
        raise DatasetValidationError(
            "Decision timeline point references a different timeframe plan."
        )
    raw_window_flow = windows_data.get("flow")
    if not isinstance(raw_window_flow, Sequence) or isinstance(raw_window_flow, (str, bytes)):
        raise DatasetValidationError("Hierarchical window flow must be a sequence.")
    if [str(value).strip().upper() for value in raw_window_flow] != flow:
        raise DatasetValidationError("Hierarchical window flow does not match timeframe_plan.")

    setup_archive = candle_map.get(setup_timeframe, ())
    setup_times = candle_open_times.get(setup_timeframe, ())
    setup_closes = candle_close_times.get(setup_timeframe, ())
    setup_index = _finite_int(windows_data.get("setup_candle_index"))
    setup_candle_time = parse_timestamp(windows_data.get("setup_candle_time"))
    if setup_index is None or setup_candle_time is None:
        raise DatasetValidationError(
            "Decision timeline point has no valid closed setup parent candle."
        )
    if setup_index < 0 or setup_index >= len(setup_archive):
        raise DatasetValidationError("Setup parent candle index is outside its archive.")
    if setup_times[setup_index] != setup_candle_time:
        raise DatasetValidationError(
            "Setup parent candle timestamp does not match its archive index."
        )
    if setup_closes[setup_index] > int(decision_time):
        raise DatasetValidationError(
            "Setup parent candle was not fully closed at the decision time."
        )

    closed_setup_count = bisect_right(setup_closes, int(decision_time))
    if closed_setup_count == 0 or setup_index != closed_setup_count - 1:
        raise DatasetValidationError(
            "Setup parent candle is not the latest closed candle at the decision time."
        )

    scoped_candles: Dict[str, List[Any]] = {
        timeframe: [] for timeframe in SUPPORTED_TIMEFRAMES
    }
    setup_lookback = _finite_int(lookbacks.get(setup_timeframe))
    if setup_lookback is None or setup_lookback <= 0:
        setup_lookback = 32
    setup_start_index = max(0, closed_setup_count - setup_lookback)
    scoped_candles[setup_timeframe] = setup_archive[
        setup_start_index:closed_setup_count
    ]

    raw_levels = windows_data.get("levels", [])
    if not isinstance(raw_levels, Sequence) or isinstance(raw_levels, (str, bytes)):
        raise DatasetValidationError("Hierarchical timeframe levels must be a sequence.")
    if len(raw_levels) != len(flow) - 1:
        raise DatasetValidationError(
            "Hierarchical timeframe level count does not match timeframe_plan.flow."
        )

    previous_parent_indices = {setup_index}
    level_summaries: List[Dict[str, Any]] = []
    total_incomplete_windows = 0
    total_windows = 0

    for level_index, raw_level in enumerate(raw_levels):
        if not isinstance(raw_level, Mapping):
            raise DatasetValidationError(
                f"Hierarchical timeframe level {level_index + 1} is malformed."
            )

        parent_timeframe = flow[level_index]
        child_timeframe = flow[level_index + 1]
        parent_duration = int(TIMEFRAME_SECONDS[parent_timeframe])
        child_duration = int(TIMEFRAME_SECONDS[child_timeframe])
        if child_duration <= 0 or parent_duration % child_duration != 0:
            raise DatasetValidationError(
                f"{child_timeframe} does not divide evenly into {parent_timeframe}."
            )
        expected_child_count = parent_duration // child_duration

        expected_role = (
            "ENTRY" if len(flow) == 2
            else "CONFIRMATION" if level_index == 0
            else "PRECISE_ENTRY"
        )
        if str(raw_level.get("parent_timeframe", "")).strip().upper() != parent_timeframe:
            raise DatasetValidationError(
                f"Hierarchical level {level_index + 1} has the wrong parent timeframe."
            )
        if str(raw_level.get("child_timeframe", "")).strip().upper() != child_timeframe:
            raise DatasetValidationError(
                f"Hierarchical level {level_index + 1} has the wrong child timeframe."
            )
        if _finite_int(raw_level.get("expected_child_count_per_parent")) != expected_child_count:
            raise DatasetValidationError(
                f"Hierarchical level {level_index + 1} has an invalid candle ratio."
            )
        if str(raw_level.get("child_role", "")).strip().upper() != expected_role:
            raise DatasetValidationError(
                f"Hierarchical level {level_index + 1} has an invalid child role."
            )

        windows = raw_level.get("windows", [])
        if not isinstance(windows, Sequence) or isinstance(windows, (str, bytes)):
            raise DatasetValidationError(
                f"Hierarchical level {level_index + 1} windows must be a sequence."
            )
        if len(windows) != len(previous_parent_indices):
            raise DatasetValidationError(
                f"Hierarchical level {level_index + 1} does not contain one window per parent candle."
            )

        parent_archive = candle_map.get(parent_timeframe, ())
        parent_open_times = candle_open_times.get(parent_timeframe, ())
        parent_close_times = candle_close_times.get(parent_timeframe, ())
        child_archive = candle_map.get(child_timeframe, ())
        child_open_times = candle_open_times.get(child_timeframe, ())
        child_indices: List[int] = []
        seen_parent_indices: set[int] = set()
        seen_child_indices: set[int] = set()
        complete_window_count = 0

        for window_index, window in enumerate(windows):
            if not isinstance(window, Mapping):
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} window {window_index} is malformed."
                )

            parent_index = _finite_int(window.get("parent_candle_index"))
            child_start = _finite_int(window.get("child_start_index"))
            child_end = _finite_int(window.get("child_end_index"))
            available_count = _finite_int(window.get("available_child_count"))
            expected_in_window = _finite_int(window.get("expected_child_count"))
            if None in (parent_index, child_start, child_end, available_count, expected_in_window):
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} contains invalid candle indexes."
                )
            if parent_index not in previous_parent_indices:
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} is not nested under its selected parent candle."
                )
            if parent_index in seen_parent_indices:
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} repeats a parent candle window."
                )
            seen_parent_indices.add(parent_index)

            if parent_index < 0 or parent_index >= len(parent_archive):
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} parent index is outside its archive."
                )
            if not (0 <= child_start <= child_end <= len(child_archive)):
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} child range is outside its archive."
                )
            if child_end - child_start != available_count:
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} child range count is inconsistent."
                )
            if expected_in_window != expected_child_count:
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} expected child count is inconsistent."
                )
            if available_count < 0 or available_count > expected_child_count:
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} contains too many child candles."
                )

            parent_time = parent_open_times[parent_index]
            stored_parent_time = parse_timestamp(window.get("parent_candle_time"))
            if stored_parent_time != parent_time:
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} parent timestamp does not match its index."
                )
            parent_end_time = parent_time + parent_duration
            if parent_close_times[parent_index] > int(decision_time):
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} parent candle was not closed at the decision time."
                )

            candidate_start = bisect_left(child_open_times, parent_time)
            candidate_end = bisect_left(child_open_times, parent_end_time)
            if child_start != candidate_start or child_end > candidate_end:
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} child range does not belong to its parent interval."
                )

            complete_value = window.get("complete")
            if not isinstance(complete_value, bool):
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} completeness flag must be boolean."
                )
            is_complete = complete_value
            if is_complete != (available_count == expected_child_count):
                raise DatasetValidationError(
                    f"Hierarchical level {level_index + 1} has an inconsistent completeness flag."
                )
            if is_complete:
                complete_window_count += 1

            for child_index in range(child_start, child_end):
                if child_index in seen_child_indices:
                    raise DatasetValidationError(
                        f"Hierarchical level {level_index + 1} repeats a child candle."
                    )
                seen_child_indices.add(child_index)
                child_open_time = child_open_times[child_index]
                child_close_time = child_open_time + child_duration
                if (
                    child_open_time < parent_time
                    or child_close_time > parent_end_time
                    or child_close_time > int(decision_time)
                ):
                    raise DatasetValidationError(
                        f"A {child_timeframe} candle is outside its closed {parent_timeframe} parent window."
                    )
                if (child_open_time - parent_time) % child_duration != 0:
                    raise DatasetValidationError(
                        f"A {child_timeframe} candle is not aligned to its {parent_timeframe} parent window."
                    )
                if is_complete:
                    expected_open_time = parent_time + (child_index - child_start) * child_duration
                    if child_open_time != expected_open_time:
                        raise DatasetValidationError(
                            f"A complete {child_timeframe} window is not chronologically aligned."
                        )
                child_indices.append(child_index)

        if seen_parent_indices != previous_parent_indices:
            raise DatasetValidationError(
                f"Hierarchical level {level_index + 1} is missing one or more parent windows."
            )

        child_indices.sort()
        selected_child_candles = [child_archive[index] for index in child_indices]
        scoped_candles[child_timeframe] = selected_child_candles
        previous_parent_indices = set(child_indices)

        total_windows += len(windows)
        total_incomplete_windows += len(windows) - complete_window_count
        level_summaries.append(
            {
                "level": level_index + 1,
                "parent_timeframe": parent_timeframe,
                "child_timeframe": child_timeframe,
                "child_role": expected_role,
                "parent_candle_count": len(windows),
                "selected_child_candle_count": len(child_indices),
                "expected_child_count_per_parent": expected_child_count,
                "complete_parent_window_count": complete_window_count,
                "partial_parent_window_count": len(windows) - complete_window_count,
            }
        )

    status = str(windows_data.get("status", "")).strip().upper()
    if len(flow) == 1:
        if status != "SINGLE_TIMEFRAME":
            raise DatasetValidationError(
                "Single-timeframe decision point has an invalid hierarchy status."
            )
    elif status not in {"COMPLETE", "PARTIAL"}:
        raise DatasetValidationError(
            f"Decision point has an unusable hierarchical status: {status or 'MISSING'}."
        )
    if len(flow) > 1:
        expected_status = "PARTIAL" if total_incomplete_windows else "COMPLETE"
        if status != expected_status:
            raise DatasetValidationError(
                "Decision point hierarchy status does not match its child-window completeness."
            )

    selected_counts = {
        timeframe: len(scoped_candles.get(timeframe, []))
        for timeframe in flow
    }
    summary = {
        "mode": "COARSE_TO_FINE",
        "schema_version": AUTONOMOUS_HIERARCHICAL_EXECUTION_SCHEMA_VERSION,
        "plan_id": str(timeframe_plan["configuration_id"]),
        "flow": list(flow),
        "status": status,
        "setup_timeframe": setup_timeframe,
        "setup_candle_index": int(setup_index),
        "setup_candle_time": int(setup_candle_time),
        "setup_history_candle_count": len(scoped_candles[setup_timeframe]),
        "selected_candle_count_by_timeframe": selected_counts,
        "parent_child_window_count": total_windows,
        "incomplete_parent_child_window_count": total_incomplete_windows,
        "levels": level_summaries,
    }
    return scoped_candles, summary


def _autonomous_chronological_split(
    sample_metadata: Sequence[Mapping[str, Any]],
    fractions: Sequence[float],
) -> Dict[str, Any]:
    """Create chronological splits and purge labels crossing split boundaries."""
    train_fraction, validation_fraction, _ = _validate_split_fractions(fractions)
    count = len(sample_metadata)
    ordered = sorted(
        range(count),
        key=lambda index: (
            int(sample_metadata[index].get("decision_time", 0)),
            str(sample_metadata[index].get("sample_id", "")),
        ),
    )
    if count == 0:
        return {
            "mode": "CHRONOLOGICAL_PURGED",
            "train_indices": [],
            "validation_indices": [],
            "test_indices": [],
            "purged_train_count": 0,
            "purged_validation_count": 0,
            "warnings": ["No eligible samples are available for splitting."],
        }
    if count < 3:
        return {
            "mode": "CHRONOLOGICAL_PURGED",
            "train_indices": ordered,
            "validation_indices": [],
            "test_indices": [],
            "purged_train_count": 0,
            "purged_validation_count": 0,
            "boundary_times": {},
            "warnings": [
                "At least three eligible samples are required for separate train, validation and test splits."
            ],
        }

    train_end = max(1, min(count - 2, int(math.floor(count * train_fraction))))
    validation_end = max(
        train_end + 1,
        min(count - 1, int(math.floor(count * (train_fraction + validation_fraction)))),
    )
    train_candidates = ordered[:train_end]
    validation_candidates = ordered[train_end:validation_end]
    test_indices = ordered[validation_end:]
    validation_start = int(sample_metadata[validation_candidates[0]]["decision_time"])
    test_start = int(sample_metadata[test_indices[0]]["decision_time"])

    def known_before(index: int, boundary: int) -> bool:
        known_at = parse_timestamp(sample_metadata[index].get("label_available_at"))
        return known_at is not None and known_at < boundary

    train_indices = [index for index in train_candidates if known_before(index, validation_start)]
    validation_indices = [index for index in validation_candidates if known_before(index, test_start)]
    warnings: List[str] = []
    if not train_indices:
        warnings.append("The chronological purge removed every training sample.")
    if not validation_indices:
        warnings.append("The chronological purge removed every validation sample.")
    if not test_indices:
        warnings.append("The test split is empty.")
    return {
        "mode": "CHRONOLOGICAL_PURGED",
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "test_indices": test_indices,
        "purged_train_count": len(train_candidates) - len(train_indices),
        "purged_validation_count": len(validation_candidates) - len(validation_indices),
        "boundary_times": {
            "validation_start": validation_start,
            "test_start": test_start,
        },
        "warnings": warnings,
    }



def _autonomous_feature_record(
    decision_time: int,
    timeline_point: Mapping[str, Any],
    market_history: Any,
    feature_module: Any,
    *,
    hierarchical_scan: Mapping[str, Any],
    manual_zones_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
) -> Tuple[np.ndarray, Dict[str, Any], Optional[float], Optional[float]]:
    """Build point-in-time market and Price Action features."""

    target_time = int(decision_time)

    # Build the model input from market and Price Action features only.
    vector = np.asarray(
        feature_module.combined_market_state_at(
            market_history,
            target_time,
            manual_zones_by_timeframe=manual_zones_by_timeframe,
        ),
        dtype=np.float32,
    ).reshape(-1)

    feature_names = tuple(
        str(item) for item in feature_module.COMBINED_MARKET_STATE_FEATURE_NAMES
    )
    expected_size = int(feature_module.COMBINED_MARKET_STATE_FEATURE_SIZE)

    if vector.shape != (expected_size,) or len(feature_names) != expected_size:
        raise DatasetValidationError(
            "The autonomous feature vector does not match COMBINED_MARKET_STATE_FEATURE_NAMES."
        )

    if not np.all(np.isfinite(vector)):
        raise DatasetValidationError(
            "The autonomous combined feature vector contains NaN or infinity."
        )

    # Combined metadata keeps the market-history chronology contract explicit.
    feature_metadata = feature_module.combined_market_state_metadata_at(
        market_history,
        target_time,
    )

    if not isinstance(feature_metadata, Mapping):
        raise DatasetValidationError(
            "combined_market_state_metadata_at returned invalid metadata."
        )
    reported_feature_kind = str(
        feature_metadata.get("combined_feature_schema_kind", "")
    ).strip().upper()
    if reported_feature_kind != AUTONOMOUS_FEATURE_SCHEMA_KIND:
        raise DatasetValidationError(
            "The feature engine returned an incompatible combined feature schema kind."
        )

    market_metadata = feature_metadata.get("market_history", {})
    if not isinstance(market_metadata, Mapping):
        raise DatasetValidationError(
            "Combined feature metadata has no market-history metadata."
        )

    timeframes = market_metadata.get("timeframes", {})
    if not isinstance(timeframes, Mapping):
        raise DatasetValidationError(
            "Combined market-history metadata has no timeframe map."
        )

    latest_close_times: Dict[str, Optional[int]] = {}
    closed_counts: Dict[str, int] = {}

    for timeframe in SUPPORTED_TIMEFRAMES:
        info = timeframes.get(timeframe, {})
        if not isinstance(info, Mapping):
            info = {}

        latest_open = parse_timestamp(info.get("latest_closed_candle_time"))
        latest_close = (
            latest_open + int(TIMEFRAME_SECONDS[timeframe])
            if latest_open is not None
            else None
        )

        if latest_close is not None and latest_close > target_time:
            raise DatasetValidationError(
                f"Future {timeframe} candle leaked into decision time {target_time}."
            )

        latest_close_times[timeframe] = latest_close
        closed_counts[timeframe] = int(
            _finite_int(info.get("closed_candle_count")) or 0
        )

    # Reference price and ATR remain sourced from the same closed market history.
    current_price = _finite_float(
        feature_module.current_price_at(market_history, target_time)
    )
    atr = _finite_float(
        feature_module.atr_at(market_history, target_time)
    )
    if atr is not None and atr <= 0.0:
        atr = None

    manual_zone_count = sum(
        len(zones)
        for zones in (manual_zones_by_timeframe or {}).values()
        if isinstance(zones, Sequence) and not isinstance(zones, (str, bytes))
    )
    point_metadata = {
        key: value
        for key, value in timeline_point.items()
        if key != "coarse_to_fine_windows"
    }
    metadata = {
        **point_metadata,
        "timeframe_plan_id": str(hierarchical_scan.get("plan_id", "")),
        "timeframe_flow": list(hierarchical_scan.get("flow", [])),
        "hierarchical_scan": dict(hierarchical_scan),
        "decision_time": target_time,
        "feature_cutoff_time": target_time,
        "latest_closed_candle_close_time_by_timeframe": latest_close_times,
        "closed_candle_counts_by_timeframe": closed_counts,
        "current_price_at_decision": current_price,
        "atr_at_decision": atr,
        "price_action_schema_version": int(feature_module.PRICE_ACTION_SCHEMA_VERSION),
        "combined_feature_schema_version": int(
            feature_module.COMBINED_MARKET_FEATURE_SCHEMA_VERSION
        ),
        "user_profile_included_in_model_input": False,
        "manual_zone_count_at_decision": int(manual_zone_count),
    }

    return vector, metadata, current_price, atr


def _autonomous_learning_setups(bundle: Mapping[str, Any]) -> List[Any]:
    """Return normalized Learning setups used for manual-zone context."""
    learning = bundle.get("learning_setups", {})
    if not isinstance(learning, Mapping):
        raise DatasetValidationError("data_bundle.learning_setups must be a mapping.")
    normalized = learning.get("normalized", [])
    if normalized is None:
        return []
    if isinstance(normalized, (str, bytes)) or not isinstance(normalized, Sequence):
        raise DatasetValidationError(
            "data_bundle.learning_setups.normalized must be a sequence."
        )
    return list(normalized)


def _autonomous_setup_index(setups: Sequence[Any]) -> Dict[str, Any]:
    """Index normalized Learning setups by their stable positive setup ID."""
    result: Dict[str, Any] = {}
    for setup in setups:
        setup_id = _finite_int(_get_value(setup, "id"))
        if setup_id is None or setup_id <= 0:
            continue
        result[str(setup_id)] = setup
    return result



def _autonomous_manual_zones_for_point(
    timeline_point: Mapping[str, Any],
    setups_by_id: Mapping[str, Any],
) -> Dict[str, List[Any]]:
    """Collect only manual zones attached to setups at this decision point."""
    raw_ids = timeline_point.get("manual_setup_ids", [])
    if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
        return {}

    result: Dict[str, List[Any]] = {}
    for raw_id in raw_ids:
        setup_id = _finite_int(raw_id)
        if setup_id is None:
            continue
        setup = setups_by_id.get(str(setup_id))
        if setup is None:
            continue

        timeframe = _normalize_timeframe(
            _get_value(setup, "setup_timeframe")
            or _get_value(setup, "entry_timeframe")
        )
        if timeframe is None:
            continue

        zones = _get_value(setup, "zones", [])
        if isinstance(zones, Sequence) and not isinstance(zones, (str, bytes)):
            result.setdefault(timeframe, []).extend(zones)

    return result


def _normalize_explicit_autonomous_labels(
    labels: Sequence[Mapping[str, Any]],
    label_module: Any,
) -> Dict[str, Any]:
    """Validate externally supplied autonomous labels without reinterpreting them."""
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise DatasetValidationError("labels must be a sequence of autonomous label records.")
    copied = [dict(item) for item in labels if isinstance(item, Mapping)]
    if len(copied) != len(labels):
        raise DatasetValidationError("Every explicit label must be a mapping.")
    validation = label_module.validate_autonomous_label_collection(copied)
    if not isinstance(validation, Mapping) or validation.get("valid") is not True:
        errors = validation.get("errors", []) if isinstance(validation, Mapping) else []
        raise DatasetValidationError(
            "Explicit autonomous labels are invalid: " + "; ".join(str(item) for item in errors)
        )
    eligible = [dict(item) for item in copied if item.get("training_eligible") is True]
    action_counts = {
        action: sum(1 for item in copied if item.get("action_target") == action)
        for action in AUTONOMOUS_ACTIONS
    }
    return {
        "schema_version": 1,
        "target_schema": AUTONOMOUS_DATASET_TARGET,
        "action_classes": list(AUTONOMOUS_ACTIONS),
        "action_mapping": dict(AUTONOMOUS_ACTION_TO_INDEX),
        "labels": copied,
        "training_labels": eligible,
        "excluded": [],
        "report": {
            "label_count": len(copied),
            "training_eligible_count": len(eligible),
            "action_counts": action_counts,
            "training_eligible_action_counts": {
                action: sum(1 for item in eligible if item.get("action_target") == action)
                for action in AUTONOMOUS_ACTIONS
            },
            "validation": dict(validation),
            "warnings": [],
        },
    }


def _build_autonomous_training_dataset_impl(
    market: Optional[Any] = None,
    setups: Optional[Sequence[Any]] = None,
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
    *,
    data_bundle: Optional[Mapping[str, Any]] = None,
    identity: Optional[Mapping[str, Any]] = None,
    labels: Optional[Sequence[Mapping[str, Any]]] = None,
    relevance_bundle: Optional[Mapping[str, Any]] = None,
    split_fractions: Sequence[float] = DEFAULT_SPLIT_FRACTIONS,
    include_unlabelled_candidates: bool = True,
    require_identity: bool = True,
    _progress: Optional[_PhaseBProgress] = None,
    **legacy_options: Any,
) -> Dict[str, Any]:
    """Build a BUY/SELL and ENTRY/SL/TP training dataset.

    The preferred input is the schema-v4 bundle returned by
    engine.data.prepare_training_data. Features combine point-in-time market
    observations and Price Action measurements. Validated MANUAL SETUPS provide
    BUY/SELL labels and ENTRY/SL/TP targets. Chart samples without validated
    manual trade targets are not
    converted into action labels. Former orchestration options for heuristic
    non-trade labels are accepted for compatibility but ignored.
    """
    supported_legacy_options = {
        "allow_heuristic_wait_training",
        "wait_sample_weight",
        "wait_exclusion_seconds",
    }
    unexpected_options = set(legacy_options) - supported_legacy_options
    if unexpected_options:
        names = ", ".join(sorted(str(name) for name in unexpected_options))
        raise TypeError(f"Unexpected keyword option(s): {names}.")
    if _progress is not None:
        _progress.update(
            20,
            "B1/8 INPUT VALIDATION",
            "Validating the prepared Training Data Bundle and its identity.",
        )

    if isinstance(market, Mapping) and data_bundle is None:
        data_bundle = market
        market = None
    if not isinstance(data_bundle, Mapping):
        raise DatasetValidationError(
            "Autonomous dataset construction requires a schema-v4 data_bundle from engine.data.prepare_training_data. "
            "The legacy argument form is available through build_legacy_training_dataset."
        )
    bundle = dict(data_bundle)
    bundle_version = _finite_int(bundle.get("schema_version")) or 0
    if bundle_version < 4:
        raise DatasetValidationError("Hierarchical dataset construction requires data bundle schema version 4 or newer.")

    bundle_validation = bundle.get("validation", {})
    if isinstance(bundle_validation, Mapping) and bundle_validation.get("valid") is False:
        errors = bundle_validation.get("errors", [])
        raise DatasetValidationError(
            "The source training bundle is invalid: " + "; ".join(str(item) for item in errors)
        )

    identity_source = identity if identity is not None else bundle.get("identity")
    resolved_identity = _autonomous_identity_payload(identity_source)
    bundle_identity = _autonomous_identity_payload(bundle.get("identity"))
    if resolved_identity != bundle_identity:
        raise DatasetValidationError("The supplied identity does not match the source training bundle.")
    resolved_market = str(bundle.get("market", market or "")).strip().upper()
    if not resolved_market:
        resolved_market = resolved_identity["market"]
    if resolved_market != resolved_identity["market"]:
        raise DatasetValidationError("Dataset market does not match the supplied customer identity.")
    if market is not None and not isinstance(market, Mapping):
        if str(market).strip().upper() != resolved_market:
            raise DatasetValidationError("Requested market does not match the source training bundle.")
    if require_identity and not resolved_identity:
        raise DatasetValidationError("A complete customer identity is required.")
    if relevance_bundle is not None:
        raise DatasetValidationError(
            "relevance_bundle is not part of the autonomous combined feature schema."
        )
    if setups is not None or candles_by_timeframe is not None:
        raise DatasetValidationError(
            "Do not combine a schema-v4 data_bundle with legacy setups/candles arguments."
        )

    historical = bundle.get("historical_data", {})
    if not isinstance(historical, Mapping):
        raise DatasetValidationError("data_bundle.historical_data must be a mapping.")
    candle_map = _normalize_autonomous_candle_map(
        historical.get("candles_by_timeframe", {})
    )
    timeframe_plan = _autonomous_timeframe_plan(bundle, candle_map)
    timeline_by_time, timeline_times = _autonomous_timeline_index(
        bundle.get("decision_timeline", [])
    )
    if not timeline_times:
        raise DatasetValidationError("The source bundle contains no decision timeline points.")

    candle_open_times = {
        timeframe: [int(_normalize_candle_time(candle)) for candle in candle_map.get(timeframe, [])]
        for timeframe in timeframe_plan["flow"]
    }
    candle_close_times = {
        timeframe: [
            open_time + int(TIMEFRAME_SECONDS[timeframe])
            for open_time in candle_open_times[timeframe]
        ]
        for timeframe in timeframe_plan["flow"]
    }

    print(
        "[PHASE B][TIMEFRAMES] "
        f"flow={' > '.join(timeframe_plan['flow'])} | "
        f"setup={timeframe_plan['setup_timeframe']} | "
        f"entry={timeframe_plan['entry_timeframe']} | "
        f"precise={timeframe_plan['precise_timeframe'] or 'n/a'} | "
        f"plan={timeframe_plan['configuration_id']}",
        flush=True,
    )
    if _progress is not None:
        _progress.update(
            21,
            "B1/8 SOURCE VALIDATION",
            "Bundle identity, timeframe plan, nested windows and historical data were validated.",
        )

    feature_module = _load_autonomous_feature_module()
    raw_lookbacks = getattr(feature_module, "LOOKBACK_BY_TIMEFRAME", {})
    lookbacks = raw_lookbacks if isinstance(raw_lookbacks, Mapping) else {}

    # An empty prepared history is sufficient to capture the static feature contract.
    contract_market_history = feature_module.prepare_market_history({})

    label_module = _load_autonomous_label_module()
    feature_names = tuple(
        str(item) for item in feature_module.COMBINED_MARKET_STATE_FEATURE_NAMES
    )
    feature_count = int(feature_module.COMBINED_MARKET_STATE_FEATURE_SIZE)
    if feature_count <= 0 or len(feature_names) != feature_count or len(set(feature_names)) != feature_count:
        raise DatasetValidationError("The autonomous combined feature schema is empty, inconsistent or contains duplicate names.")

    learning_setups = _autonomous_learning_setups(bundle)
    setups_by_id = _autonomous_setup_index(learning_setups)

    contract_metadata = feature_module.combined_market_state_metadata_at(
        contract_market_history,
        timeline_times[0],
    )
    if not isinstance(contract_metadata, Mapping):
        raise DatasetValidationError(
            "The combined feature engine returned invalid schema metadata."
        )
    raw_price_action_contract = contract_metadata.get("price_action", {})
    if not isinstance(raw_price_action_contract, Mapping):
        raise DatasetValidationError(
            "The combined feature metadata has no valid Price Action contract."
        )
    price_action_contract = dict(raw_price_action_contract)
    if not isinstance(price_action_contract.get("dictionary"), Mapping):
        raise DatasetValidationError(
            "The Price Action contract does not contain its numeric dictionary."
        )
    price_action_contract_hash = hashlib.sha256(
        json.dumps(
            price_action_contract,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()

    if _progress is not None:
        _progress.update(
            22,
            "B2/8 LABEL GENERATION",
            "Building BUY and SELL labels from validated manual trade targets.",
        )

    if labels is None:
        label_bundle = label_module.build_autonomous_labels_from_bundle(bundle)
    else:
        label_bundle = _normalize_explicit_autonomous_labels(labels, label_module)

    if str(label_bundle.get("target_schema", "")).strip() != AUTONOMOUS_DATASET_TARGET:
        raise DatasetValidationError("The autonomous label engine target schema does not match the dataset contract.")
    label_action_mapping = getattr(label_module, "AUTONOMOUS_ACTION_TO_INDEX", {})
    if dict(label_action_mapping) != AUTONOMOUS_ACTION_TO_INDEX:
        raise DatasetValidationError("The action index mapping differs between dataset.py and labels.py.")

    label_records = label_bundle.get("labels", [])
    if not isinstance(label_records, Sequence) or isinstance(label_records, (str, bytes)):
        raise DatasetValidationError("The autonomous label engine returned an invalid label collection.")
    label_validation = label_module.validate_autonomous_label_collection(label_records)
    if not isinstance(label_validation, Mapping) or label_validation.get("valid") is not True:
        errors = label_validation.get("errors", []) if isinstance(label_validation, Mapping) else []
        raise DatasetValidationError(
            "Autonomous labels failed validation: " + "; ".join(str(item) for item in errors)
        )

    if _progress is not None:
        _progress.update(
            23,
            "B2/8 LABEL VALIDATION",
            f"Label generation completed; received {len(label_records)} label records.",
        )

    features_by_sample: Dict[str, np.ndarray] = {}
    metadata_by_sample: Dict[str, Dict[str, Any]] = {}
    raw_prices_by_sample: Dict[str, List[float]] = {}
    normalized_prices_by_sample: Dict[str, List[float]] = {}
    price_masks_by_sample: Dict[str, List[bool]] = {}
    excluded_samples: List[Dict[str, Any]] = []
    timeline_sample_ids: set[str] = set()
    
    # Reuse features for labels sharing the same decision timestamp.
    feature_cache_by_decision_time: Dict[
        int,
        Tuple[np.ndarray, Dict[str, Any], Optional[float], Optional[float]],
    ] = {}

    # Cache failures too, so invalid timestamps are not processed repeatedly.
    feature_errors_by_decision_time: Dict[int, str] = {}

    hierarchical_status_counts: Dict[str, int] = {
        "COMPLETE": 0,
        "PARTIAL": 0,
        "SINGLE_TIMEFRAME": 0,
    }
    hierarchical_candle_totals: Dict[str, int] = {
        timeframe: 0 for timeframe in timeframe_plan["flow"]
    }
    hierarchical_window_count = 0
    hierarchical_incomplete_window_count = 0
    market_history_cache_totals: Dict[str, Any] = {
        "prepared_scope_count": 0,
        "feature_cache_limit_per_timeframe": 4096,
        "normalization_passes": 0,
        "queries": 0,
        "feature_cache_hits": 0,
        "feature_cache_misses": 0,
        "feature_cache_size_by_timeframe": {
            timeframe: 0 for timeframe in SUPPORTED_TIMEFRAMES
        },
        "candle_count_by_timeframe": {
            timeframe: 0 for timeframe in SUPPORTED_TIMEFRAMES
        },
        "loaded_timeframes": list(timeframe_plan["flow"]),
    }

    label_record_count = len(label_records)
    if _progress is not None:
        _progress.update(
            23,
            "B3-B6/8 COMBINED FEATURE GENERATION",
            "Generating point-in-time Market and Price Action features.",
        )

    for label_index, label in enumerate(label_records):
        if _progress is not None:
            _progress.update_fraction(
                23.0,
                35.0,
                label_index,
                max(label_record_count, 1),
                "B3-B6/8 COMBINED FEATURE GENERATION",
                f"Processing label records {label_index + 1}/{label_record_count}; "
                f"unique feature timestamps={len(feature_cache_by_decision_time)}.",
            )

        if not isinstance(label, Mapping):
            excluded_samples.append({"index": label_index, "reason": "Autonomous label must be a mapping."})
            continue
        sample_id = str(label.get("sample_id", "")).strip()
        decision_time = parse_timestamp(label.get("decision_time"))
        if not _identity_matches(label, resolved_identity):
            excluded_samples.append({"index": label_index, "sample_id": sample_id or None, "reason": "Label identity does not match the source training bundle."})
            continue
        if not sample_id or decision_time is None:
            excluded_samples.append({"index": label_index, "sample_id": sample_id or None, "reason": "Label is missing sample_id or decision_time."})
            continue
        if decision_time not in timeline_by_time:
            excluded_samples.append({"sample_id": sample_id, "decision_time": decision_time, "reason": "Label decision time is absent from the source decision timeline."})
            continue
        if sample_id in timeline_sample_ids:
            excluded_samples.append({"sample_id": sample_id, "decision_time": decision_time, "reason": "Duplicate sample_id was ignored."})
            continue
        timeline_sample_ids.add(sample_id)

        
        cached_feature = feature_cache_by_decision_time.get(decision_time)

        if cached_feature is None:
            cached_error = feature_errors_by_decision_time.get(decision_time)

            if cached_error is not None:
                excluded_samples.append({
                    "sample_id": sample_id,
                    "decision_time": decision_time,
                    "reason": f"FEATURE_ERROR: {cached_error}",
                })
                continue

            try:
                timeline_point = timeline_by_time[decision_time]
                scoped_candles, hierarchical_scan = _autonomous_hierarchical_market_view(
                    timeline_point,
                    decision_time,
                    timeframe_plan,
                    candle_map,
                    candle_open_times,
                    candle_close_times,
                    lookbacks,
                )
                market_history = feature_module.prepare_market_history(scoped_candles)
                manual_zones = _autonomous_manual_zones_for_point(
                    timeline_point,
                    setups_by_id,
                )
                cached_feature = _autonomous_feature_record(
                    decision_time,
                    timeline_point,
                    market_history,
                    feature_module,
                    hierarchical_scan=hierarchical_scan,
                    manual_zones_by_timeframe=manual_zones,
                )

                hierarchical_status_counts[hierarchical_scan["status"]] = (
                    hierarchical_status_counts.get(hierarchical_scan["status"], 0) + 1
                )
                for timeframe, selected_count in hierarchical_scan[
                    "selected_candle_count_by_timeframe"
                ].items():
                    hierarchical_candle_totals[timeframe] = (
                        hierarchical_candle_totals.get(timeframe, 0) + int(selected_count)
                    )
                hierarchical_window_count += int(
                    hierarchical_scan.get("parent_child_window_count", 0)
                )
                hierarchical_incomplete_window_count += int(
                    hierarchical_scan.get("incomplete_parent_child_window_count", 0)
                )

                cache_info = market_history.cache_info()
                market_history_cache_totals["prepared_scope_count"] += 1
                for cache_key in (
                    "normalization_passes",
                    "queries",
                    "feature_cache_hits",
                    "feature_cache_misses",
                ):
                    market_history_cache_totals[cache_key] += int(
                        cache_info.get(cache_key, 0)
                    )
                for timeframe, value in cache_info.get(
                    "feature_cache_size_by_timeframe", {}
                ).items():
                    market_history_cache_totals["feature_cache_size_by_timeframe"][
                        timeframe
                    ] += int(value)
                for timeframe, value in cache_info.get(
                    "candle_count_by_timeframe", {}
                ).items():
                    market_history_cache_totals["candle_count_by_timeframe"][
                        timeframe
                    ] += int(value)

            except (DatasetError, TypeError, ValueError, KeyError, RuntimeError) as error:
                feature_errors_by_decision_time[decision_time] = str(error)

                excluded_samples.append({
                    "sample_id": sample_id,
                    "decision_time": decision_time,
                    "reason": f"FEATURE_ERROR: {error}",
                })
                continue

            feature_cache_by_decision_time[decision_time] = cached_feature

        vector, feature_metadata, current_price, atr = cached_feature


        action = str(label.get("action_target", "")).strip().upper()
        expected_action_index = AUTONOMOUS_ACTION_TO_INDEX.get(action)
        supplied_action_index = _finite_int(label.get("action_index"))
        if expected_action_index is None:
            excluded_samples.append({
                "sample_id": sample_id,
                "decision_time": decision_time,
                "reason": "Only BUY and SELL action targets are supported.",
            })
            continue
        if supplied_action_index != expected_action_index:
            excluded_samples.append({
                "sample_id": sample_id,
                "decision_time": decision_time,
                "reason": "Action target and action index do not match the BUY/SELL schema.",
            })
            continue

        raw_targets = [
            _finite_float(label.get("entry_target")),
            _finite_float(label.get("stop_loss_target")),
            _finite_float(label.get("take_profit_target")),
        ]
        masks = label.get("price_target_mask", {})
        if not isinstance(masks, Mapping):
            masks = {}
        price_mask = [
            masks.get("entry") is True,
            masks.get("stop_loss") is True,
            masks.get("take_profit") is True,
        ]
        raw_values = [float(value) if value is not None else 0.0 for value in raw_targets]
        normalized_values = [0.0, 0.0, 0.0]

        if action in AUTONOMOUS_ACTIONS:
            if not all(price_mask) or any(value is None or value <= 0.0 for value in raw_targets):
                excluded_samples.append({"sample_id": sample_id, "decision_time": decision_time, "reason": "BUY/SELL label is missing valid absolute price targets."})
                continue
            if current_price is None or current_price <= 0.0 or atr is None or atr <= 0.0:
                excluded_samples.append({"sample_id": sample_id, "decision_time": decision_time, "reason": "A valid current price and ATR are required to normalize ENTRY/SL/TP targets."})
                continue
            normalized_values = [
                float((float(value) - current_price) / atr)
                for value in raw_targets
            ]
            if not all(math.isfinite(value) for value in normalized_values):
                excluded_samples.append({"sample_id": sample_id, "decision_time": decision_time, "reason": "Normalized price targets contain non-finite values."})
                continue
            if action == "BUY" and not normalized_values[1] < normalized_values[0] < normalized_values[2]:
                excluded_samples.append({"sample_id": sample_id, "decision_time": decision_time, "reason": "Normalized BUY price targets violate SL < ENTRY < TP."})
                continue
            if action == "SELL" and not normalized_values[2] < normalized_values[0] < normalized_values[1]:
                excluded_samples.append({"sample_id": sample_id, "decision_time": decision_time, "reason": "Normalized SELL price targets violate TP < ENTRY < SL."})
                continue
        else:
            excluded_samples.append({"sample_id": sample_id, "decision_time": decision_time, "reason": "Unsupported action target."})
            continue

        target_available_at = parse_timestamp(label.get("target_available_at"))
        if target_available_at is None:
            target_available_at = parse_timestamp(label.get("entry_time")) or decision_time
        outcome_known_at = parse_timestamp(label.get("outcome_known_at"))
        label_available_at = max(
            value for value in (target_available_at, outcome_known_at) if value is not None
        )
        metadata = {
            **feature_metadata,
            "sample_id": sample_id,
            "sample_type": str(label.get("sample_type", "UNKNOWN")),
            "sample_origin": str(label.get("sample_origin", "UNKNOWN")),
            "action_target": action,
            "action_index": int(supplied_action_index),
            "decision_time": decision_time,
            "feature_cutoff_time": decision_time,
            "entry_time": parse_timestamp(label.get("entry_time")),
            "target_available_at": target_available_at,
            "outcome_known_at": outcome_known_at,
            "label_available_at": label_available_at,
            "training_eligible": bool(label.get("training_eligible")),
            "label_quality": str(label.get("label_quality", "UNKNOWN")),
            "sample_weight": float(label.get("sample_weight", 1.0)),
        }
        features_by_sample[sample_id] = vector
        metadata_by_sample[sample_id] = metadata
        raw_prices_by_sample[sample_id] = raw_values
        normalized_prices_by_sample[sample_id] = normalized_values
        price_masks_by_sample[sample_id] = price_mask

    if _progress is not None:
        _progress.update(
            35,
            "B3-B6/8 COMBINED FEATURE GENERATION",
            f"Combined feature generation completed for {len(feature_cache_by_decision_time)} decision times.",
        )
        _progress.update(
            36,
            "B6/8 FEATURE AND TARGET ALIGNMENT",
            f"Feature and target alignment completed for {len(features_by_sample)} sample records.",
        )

    eligible_labels: List[Dict[str, Any]] = []
    non_training_labels: List[Dict[str, Any]] = []
    for label in label_records:
        if not isinstance(label, Mapping):
            continue
        sample_id = str(label.get("sample_id", "")).strip()
        if sample_id not in features_by_sample:
            continue
        if label.get("training_eligible") is True:
            eligible_labels.append(dict(label))
        else:
            non_training_labels.append(dict(label))

    eligible_labels.sort(key=lambda item: (int(item["decision_time"]), str(item["sample_id"])))
    non_training_labels.sort(key=lambda item: (int(item["decision_time"]), str(item["sample_id"])))

    training_ids = [str(label["sample_id"]) for label in eligible_labels]
    training_features = [features_by_sample[sample_id] for sample_id in training_ids]
    training_action_targets = [int(label["action_index"]) for label in eligible_labels]
    training_price_targets = [normalized_prices_by_sample[sample_id] for sample_id in training_ids]
    training_raw_price_targets = [raw_prices_by_sample[sample_id] for sample_id in training_ids]
    training_price_masks = [price_masks_by_sample[sample_id] for sample_id in training_ids]
    training_sample_weights = [float(label.get("sample_weight", 1.0)) for label in eligible_labels]
    training_outcome_targets = [
        int(label["outcome_index"])
        if label.get("outcome_index") is not None
        else AUTONOMOUS_OUTCOME_UNKNOWN
        for label in eligible_labels
    ]
    training_outcome_mask = [value != AUTONOMOUS_OUTCOME_UNKNOWN for value in training_outcome_targets]

    def _matrix(rows: Sequence[Sequence[float]], width: int, dtype: Any = np.float32) -> np.ndarray:
        if not rows:
            return np.empty((0, width), dtype=dtype)
        array = np.asarray(rows, dtype=dtype)
        if array.shape != (len(rows), width):
            raise DatasetValidationError("A generated autonomous target matrix has an invalid shape.")
        return array

    feature_matrix = _matrix(training_features, feature_count, np.float32)
    action_array = np.asarray(training_action_targets, dtype=np.int64)
    price_target_array = _matrix(training_price_targets, 3, np.float32)
    raw_price_target_array = _matrix(training_raw_price_targets, 3, np.float64)
    price_mask_array = _matrix(training_price_masks, 3, np.bool_)
    sample_weight_array = np.asarray(training_sample_weights, dtype=np.float32)
    outcome_array = np.asarray(training_outcome_targets, dtype=np.int64)
    outcome_mask_array = np.asarray(training_outcome_mask, dtype=np.bool_)

    sample_metadata = [metadata_by_sample[sample_id] for sample_id in training_ids]
    label_metadata = []
    for label, sample_id in zip(eligible_labels, training_ids):
        label_metadata.append({
            **dict(label),
            "normalized_price_targets_atr": list(normalized_prices_by_sample[sample_id]),
            "raw_price_targets": list(raw_prices_by_sample[sample_id]),
            "price_target_units": AUTONOMOUS_PRICE_TARGET_UNITS,
        })

    if _progress is not None:
        _progress.update(
            37,
            "B7/8 TARGET PREPARATION",
            "Building aligned target arrays and chronological train, validation and test splits.",
        )

    split = _autonomous_chronological_split(sample_metadata, split_fractions)
    candidate_ids = [str(label["sample_id"]) for label in non_training_labels] if include_unlabelled_candidates else []
    candidate_features = _matrix(
        [features_by_sample[sample_id] for sample_id in candidate_ids],
        feature_count,
        np.float32,
    )
    candidate_metadata = [metadata_by_sample[sample_id] for sample_id in candidate_ids]
    candidate_label_metadata = [dict(label) for label in non_training_labels if str(label.get("sample_id", "")) in set(candidate_ids)]

    if _progress is not None:
        _progress.update(
            38,
            "B7/8 DATASET ASSEMBLY",
            "Target arrays, candidate arrays and chronological splits are ready.",
        )

    feature_schema_hash = hashlib.sha256("\n".join(feature_names).encode("utf-8")).hexdigest()
    label_payload = [
        {
            "sample_id": str(label.get("sample_id")),
            "decision_time": parse_timestamp(label.get("decision_time")),
            "action_index": int(label.get("action_index", -1)),
            "entry": normalized_prices_by_sample.get(str(label.get("sample_id")), [0.0, 0.0, 0.0])[0],
            "sl": normalized_prices_by_sample.get(str(label.get("sample_id")), [0.0, 0.0, 0.0])[1],
            "tp": normalized_prices_by_sample.get(str(label.get("sample_id")), [0.0, 0.0, 0.0])[2],
        }
        for label in eligible_labels
    ]
    dataset_payload = {
        "schema_version": AUTONOMOUS_DATASET_SCHEMA_VERSION,
        "target_schema": AUTONOMOUS_DATASET_TARGET,
        "feature_schema_hash": feature_schema_hash,
        "price_action_contract_sha256": price_action_contract_hash,
        "timeframe_plan_id": timeframe_plan["configuration_id"],
        "timeframe_flow": list(timeframe_plan["flow"]),
        "identity": resolved_identity,
        "market": resolved_market,
        "labels": label_payload,
    }
    dataset_id = hashlib.sha256(
        json.dumps(dataset_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()[:24]

    action_counts = {
        action: int(np.sum(action_array == index))
        for action, index in AUTONOMOUS_ACTION_TO_INDEX.items()
    }
    label_report = dict(label_bundle.get("report", {})) if isinstance(label_bundle.get("report"), Mapping) else {}
    warnings = list(label_report.get("warnings", []))
    warnings.extend(split.get("warnings", []))
    if not training_ids:
        warnings.append("No autonomous labels are currently eligible for supervised training.")
    if bool(legacy_options.get("allow_heuristic_wait_training", False)):
        warnings.append("The legacy non-trade labeling option was ignored; only BUY and SELL action labels are supported.")
    if action_counts.get("BUY", 0) == 0 or action_counts.get("SELL", 0) == 0:
        warnings.append("The eligible dataset does not contain both BUY and SELL action classes.")

    result = {
        "schema_version": AUTONOMOUS_DATASET_SCHEMA_VERSION,
        "target": AUTONOMOUS_DATASET_TARGET,
        "model_target_schema": AUTONOMOUS_DATASET_TARGET,
        "dataset_id": dataset_id,
        "identity": resolved_identity,
        "market": resolved_market,
        "timeframe_plan": dict(timeframe_plan),
        "hierarchical_execution": {
            "schema_version": AUTONOMOUS_HIERARCHICAL_EXECUTION_SCHEMA_VERSION,
            "mode": "COARSE_TO_FINE",
            "plan_id": timeframe_plan["configuration_id"],
            "flow": list(timeframe_plan["flow"]),
            "decision_timeline_count": len(timeline_times),
            "processed_decision_time_count": len(feature_cache_by_decision_time),
            "status_counts": dict(hierarchical_status_counts),
            "selected_candle_count_by_timeframe": dict(hierarchical_candle_totals),
            "parent_child_window_count": hierarchical_window_count,
            "incomplete_parent_child_window_count": hierarchical_incomplete_window_count,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "features": feature_matrix,
        "targets": action_array.copy(),
        "labels": action_array.copy(),
        "action_targets": action_array,
        "price_targets": price_target_array,
        "price_targets_raw": raw_price_target_array,
        "price_target_masks": price_mask_array,
        "sample_weights": sample_weight_array,
        "outcome_targets": outcome_array,
        "outcome_mask": outcome_mask_array,
        "feature_names": list(feature_names),
        "price_action_contract_sha256": price_action_contract_hash,
        "feature_schema": {
            "version": int(feature_module.COMBINED_MARKET_FEATURE_SCHEMA_VERSION),
            "feature_count": feature_count,
            "feature_names": list(feature_names),
            "sha256": feature_schema_hash,
            "kind": AUTONOMOUS_FEATURE_SCHEMA_KIND,
            "user_profile_included_in_model_input": False,
            "timeframe_order": list(SUPPORTED_TIMEFRAMES),
            "timeframe_plan_id": timeframe_plan["configuration_id"],
            "timeframe_flow": list(timeframe_plan["flow"]),
            "execution_mode": "COARSE_TO_FINE",
            "price_action_contract_sha256": price_action_contract_hash,
            "price_action": price_action_contract,
            "components": {
                "market": {
                    "schema_version": int(feature_module.MARKET_FEATURE_SCHEMA_VERSION),
                    "feature_count": int(feature_module.MARKET_STATE_FEATURE_SIZE),
                    "feature_names": list(feature_module.MARKET_STATE_FEATURE_NAMES),
                },
                "price_action": {
                    "schema_version": int(feature_module.PRICE_ACTION_SCHEMA_VERSION),
                    "feature_count": int(feature_module.PRICE_ACTION_STATE_FEATURE_SIZE),
                },
            },
        },
        "target_schema": {
            "version": int(getattr(label_module, "AUTONOMOUS_LABEL_SCHEMA_VERSION", 1)),
            "name": AUTONOMOUS_DATASET_TARGET,
            "action_classes": list(AUTONOMOUS_ACTIONS),
            "action_to_index": dict(AUTONOMOUS_ACTION_TO_INDEX),
            "price_fields": list(AUTONOMOUS_PRICE_FIELDS),
            "price_units": AUTONOMOUS_PRICE_TARGET_UNITS,
            "raw_price_units": AUTONOMOUS_RAW_PRICE_TARGET_UNITS,
            "outcome_unknown_value": AUTONOMOUS_OUTCOME_UNKNOWN,
        },
        "sample_metadata": sample_metadata,
        "label_metadata": label_metadata,
        "candidate_features": candidate_features,
        "candidate_metadata": candidate_metadata,
        "candidate_label_metadata": candidate_label_metadata,
        "all_sample_features": _matrix(
            [features_by_sample[key] for key in sorted(features_by_sample, key=lambda value: metadata_by_sample[value]["decision_time"])],
            feature_count,
            np.float32,
        ),
        "all_sample_metadata": [
            metadata_by_sample[key]
            for key in sorted(features_by_sample, key=lambda value: metadata_by_sample[value]["decision_time"])
        ],
        "splits": split,
        "label_report": label_report,
        "excluded_samples": excluded_samples + list(label_bundle.get("excluded", [])),
        "stats": {
            "decision_timeline_count": len(timeline_times),
            "label_count": len(label_records),
            "feature_ready_label_count": len(features_by_sample),
            "valid_sample_count": int(action_array.size),
            "labelled_example_count": int(action_array.size),
            "candidate_count": int(candidate_features.shape[0]),
            "excluded_sample_count": len(excluded_samples) + len(label_bundle.get("excluded", [])),
            "rejected_sample_count": len(excluded_samples) + len(label_bundle.get("excluded", [])),
            "feature_error_count": sum(
                1
                for item in excluded_samples
                if str(item.get("reason", "")).startswith("FEATURE_ERROR:")
            ),
            "action_counts": action_counts,
            "raw_label_action_counts": dict(label_report.get("action_counts", {})),
            "training_eligible_action_counts": dict(label_report.get("training_eligible_action_counts", {})),
            "market_candle_counts": {
                timeframe: len(candle_map.get(timeframe, []))
                for timeframe in SUPPORTED_TIMEFRAMES
            },
            "hierarchical_selected_candle_counts": dict(hierarchical_candle_totals),
            "hierarchical_parent_child_window_count": hierarchical_window_count,
            "hierarchical_incomplete_window_count": hierarchical_incomplete_window_count,
            "learning_setup_count": len(learning_setups),
            "unique_price_action_decision_times": len(feature_cache_by_decision_time),
            "combined_feature_decision_times": len(feature_cache_by_decision_time),
            "market_history_cache": market_history_cache_totals,
            "unique_feature_decision_times": len(feature_cache_by_decision_time),
            "action_classes": list(AUTONOMOUS_ACTIONS),
        },
        "warnings": warnings,
    }
    if _progress is not None:
        _progress.update(
            39,
            "B8/8 FINAL VALIDATION",
            "Validating feature schema, numeric tensors, target alignment and chronological splits.",
        )

    validation = validate_training_dataset(result)
    result["validation"] = validation
    if not validation.get("valid"):
        result["warnings"] = list(result["warnings"]) + [
            "Dataset validation failed: " + "; ".join(validation.get("errors", []))
        ]
        if _progress is not None:
            _progress.update(
                39,
                "B8/8 VALIDATION FAILED",
                "Dataset validation returned errors; Phase B is not marked complete.",
            )
    else:
        if _progress is not None:
            _progress.update(
                40,
                "B8/8 VALIDATION COMPLETE",
                "Dataset validation completed successfully.",
            )
    return result


def build_training_dataset(
    market: Optional[Any] = None,
    setups: Optional[Sequence[Any]] = None,
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
    *,
    data_bundle: Optional[Mapping[str, Any]] = None,
    identity: Optional[Mapping[str, Any]] = None,
    labels: Optional[Sequence[Mapping[str, Any]]] = None,
    relevance_bundle: Optional[Mapping[str, Any]] = None,
    split_fractions: Sequence[float] = DEFAULT_SPLIT_FRACTIONS,
    include_unlabelled_candidates: bool = True,
    require_identity: bool = True,
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
    **legacy_options: Any,
) -> Dict[str, Any]:
    """Build the autonomous dataset and report progress within 20-40 percent."""
    progress = _PhaseBProgress(progress_callback)
    print("[PHASE B] Dataset generation started.", flush=True)

    try:
        result = _build_autonomous_training_dataset_impl(
            market=market,
            setups=setups,
            candles_by_timeframe=candles_by_timeframe,
            data_bundle=data_bundle,
            identity=identity,
            labels=labels,
            relevance_bundle=relevance_bundle,
            split_fractions=split_fractions,
            include_unlabelled_candidates=include_unlabelled_candidates,
            require_identity=require_identity,
            _progress=progress,
            **legacy_options,
        )

        stats = result.get("stats", {})
        validation = result.get("validation", {})
        if not isinstance(stats, Mapping):
            stats = {}
        if not isinstance(validation, Mapping):
            validation = {}

        status = "COMPLETED" if validation.get("valid") is True else "VALIDATION_FAILED"
        print(
            "[PHASE B] " + status + " | "
            f"samples={stats.get('labelled_example_count', 0)} | "
            f"valid={stats.get('valid_sample_count', stats.get('labelled_example_count', 0))} | "
            f"excluded={stats.get('excluded_sample_count', 0)} | "
            f"feature_timestamps={stats.get('unique_feature_decision_times', 0)} | "
            f"hierarchical_windows={stats.get('hierarchical_parent_child_window_count', 0)} | "
            f"elapsed={progress.elapsed_seconds:.2f}s",
            flush=True,
        )
        return result

    except Exception as error:
        print(
            f"[PHASE B][ERROR] {progress.current_stage} | "
            f"{type(error).__name__}: {error}",
            flush=True,
        )
        raise


def _validate_hierarchical_dataset_metadata(
    dataset: Mapping[str, Any],
    metadata_collections: Sequence[Tuple[str, Any]],
    errors: List[str],
) -> None:
    """Validate the coarse-to-fine plan retained in a completed dataset."""
    if _finite_int(dataset.get("schema_version")) != AUTONOMOUS_DATASET_SCHEMA_VERSION:
        errors.append(
            f"Autonomous dataset schema_version must be {AUTONOMOUS_DATASET_SCHEMA_VERSION}."
        )

    plan = dataset.get("timeframe_plan")
    if not isinstance(plan, Mapping):
        errors.append("timeframe_plan must be a mapping.")
        return

    raw_flow = plan.get("flow")
    if not isinstance(raw_flow, Sequence) or isinstance(raw_flow, (str, bytes)) or not 1 <= len(raw_flow) <= 3:
        errors.append("timeframe_plan.flow must contain one to three timeframe values.")
        return

    flow: List[str] = []
    for value in raw_flow:
        timeframe = _normalize_timeframe(value)
        if timeframe is None or timeframe not in SUPPORTED_TIMEFRAMES:
            errors.append(f"timeframe_plan contains an unsupported timeframe: {value!r}.")
            return
        flow.append(timeframe)

    sorted_flow = sorted(flow, key=lambda item: int(TIMEFRAME_SECONDS[item]), reverse=True)
    if flow != sorted_flow or len(set(flow)) != len(flow):
        errors.append("timeframe_plan.flow must be unique and ordered from largest to smallest.")
        return

    setup_timeframe = flow[0]
    entry_timeframe = flow[1] if len(flow) > 1 else setup_timeframe
    precise_timeframe = flow[2] if len(flow) == 3 else None
    effective_entry_timeframe = precise_timeframe or entry_timeframe
    plan_id = str(plan.get("configuration_id", "")).strip()
    plan_fields = (
        ("version", _finite_int(plan.get("version")), 1),
        ("count", _finite_int(plan.get("count")), len(flow)),
        ("setup_timeframe", str(plan.get("setup_timeframe", "")).strip().upper(), setup_timeframe),
        ("entry_timeframe", str(plan.get("entry_timeframe", "")).strip().upper(), entry_timeframe),
        ("precise_timeframe", str(plan.get("precise_timeframe")).strip().upper() if plan.get("precise_timeframe") not in (None, "") else None, precise_timeframe),
        ("effective_entry_timeframe", str(plan.get("effective_entry_timeframe", "")).strip().upper(), effective_entry_timeframe),
    )
    if not plan_id:
        errors.append("timeframe_plan.configuration_id is missing.")
    for field_name, actual, expected in plan_fields:
        if actual != expected:
            errors.append(f"timeframe_plan.{field_name} does not match its flow.")
    stored_timeframes = plan.get("timeframes")
    if not isinstance(stored_timeframes, Sequence) or isinstance(stored_timeframes, (str, bytes)) or [str(item).strip().upper() for item in stored_timeframes] != flow:
        errors.append("timeframe_plan.timeframes does not match its flow.")

    execution = dataset.get("hierarchical_execution")
    if not isinstance(execution, Mapping):
        errors.append("hierarchical_execution must be a mapping.")
    else:
        if _finite_int(execution.get("schema_version")) != AUTONOMOUS_HIERARCHICAL_EXECUTION_SCHEMA_VERSION:
            errors.append("hierarchical_execution has an unsupported schema version.")
        if str(execution.get("mode", "")).strip().upper() != "COARSE_TO_FINE":
            errors.append("hierarchical_execution.mode must be COARSE_TO_FINE.")
        if str(execution.get("plan_id", "")).strip() != plan_id:
            errors.append("hierarchical_execution.plan_id does not match timeframe_plan.")
        execution_flow = execution.get("flow")
        if not isinstance(execution_flow, Sequence) or isinstance(execution_flow, (str, bytes)) or [str(item).strip().upper() for item in execution_flow] != flow:
            errors.append("hierarchical_execution.flow does not match timeframe_plan.")
        status_counts = execution.get("status_counts", {})
        processed_count = _finite_int(execution.get("processed_decision_time_count"))
        if not isinstance(status_counts, Mapping):
            errors.append("hierarchical_execution.status_counts must be a mapping.")
        else:
            counts = [_finite_int(status_counts.get(name, 0)) for name in ("COMPLETE", "PARTIAL", "SINGLE_TIMEFRAME")]
            if any(value is None or value < 0 for value in counts) or processed_count is None or processed_count < 0:
                errors.append("hierarchical_execution status totals are invalid.")
            elif sum(int(value) for value in counts) != processed_count:
                errors.append("Hierarchical status totals do not match processed decision timestamps.")

    feature_schema = dataset.get("feature_schema")
    if not isinstance(feature_schema, Mapping):
        errors.append("feature_schema must be a mapping.")
    else:
        if str(feature_schema.get("timeframe_plan_id", "")).strip() != plan_id:
            errors.append("feature_schema.timeframe_plan_id does not match timeframe_plan.")
        feature_flow = feature_schema.get("timeframe_flow")
        if not isinstance(feature_flow, Sequence) or isinstance(feature_flow, (str, bytes)) or [str(item).strip().upper() for item in feature_flow] != flow:
            errors.append("feature_schema.timeframe_flow does not match timeframe_plan.")
        if str(feature_schema.get("execution_mode", "")).strip().upper() != "COARSE_TO_FINE":
            errors.append("feature_schema.execution_mode must be COARSE_TO_FINE.")

    for collection_name, records in metadata_collections:
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            errors.append(f"{collection_name} must be a sequence.")
            continue
        for index, sample in enumerate(records):
            prefix = f"{collection_name}[{index}]"
            if not isinstance(sample, Mapping):
                errors.append(f"{prefix} must be a mapping.")
                continue
            if str(sample.get("timeframe_plan_id", "")).strip() != plan_id:
                errors.append(f"{prefix} references a different timeframe plan.")
            if sample.get("timeframe_flow") != flow:
                errors.append(f"{prefix} has a different timeframe flow.")

            scan = sample.get("hierarchical_scan")
            if not isinstance(scan, Mapping):
                errors.append(f"{prefix} has no hierarchical_scan metadata.")
                continue
            if str(scan.get("mode", "")).strip().upper() != "COARSE_TO_FINE" or str(scan.get("plan_id", "")).strip() != plan_id or scan.get("flow") != flow:
                errors.append(f"{prefix} hierarchical plan metadata does not match.")

            decision_time = parse_timestamp(sample.get("decision_time"))
            setup_time = parse_timestamp(scan.get("setup_candle_time"))
            setup_index = _finite_int(scan.get("setup_candle_index"))
            if decision_time is None or setup_time is None or setup_index is None or setup_index < 0:
                errors.append(f"{prefix} has invalid setup-candle metadata.")
            elif setup_time + int(TIMEFRAME_SECONDS[setup_timeframe]) > decision_time:
                errors.append(f"{prefix} uses an unclosed setup candle.")
            if str(scan.get("setup_timeframe", "")).strip().upper() != setup_timeframe:
                errors.append(f"{prefix} setup timeframe does not match the plan.")

            status = str(scan.get("status", "")).strip().upper()
            if status not in ({"SINGLE_TIMEFRAME"} if len(flow) == 1 else {"COMPLETE", "PARTIAL"}):
                errors.append(f"{prefix} has an invalid hierarchy status.")

            selected_counts = scan.get("selected_candle_count_by_timeframe", {})
            if not isinstance(selected_counts, Mapping):
                errors.append(f"{prefix} selected candle counts must be a mapping.")
                continue
            normalized_counts: Dict[str, int] = {}
            for timeframe in flow:
                count = _finite_int(selected_counts.get(timeframe))
                if count is None or count < 0:
                    errors.append(f"{prefix} has an invalid {timeframe} candle count.")
                    count = 0
                normalized_counts[timeframe] = count
            if normalized_counts[setup_timeframe] <= 0 or _finite_int(scan.get("setup_history_candle_count")) != normalized_counts[setup_timeframe]:
                errors.append(f"{prefix} setup-history candle count is inconsistent.")

            levels = scan.get("levels")
            if not isinstance(levels, Sequence) or isinstance(levels, (str, bytes)) or len(levels) != len(flow) - 1:
                errors.append(f"{prefix} has an invalid hierarchy level count.")
                continue
            incomplete_total = 0
            window_total = 0
            previous_child_count: Optional[int] = None
            for level_index, level in enumerate(levels):
                if not isinstance(level, Mapping):
                    errors.append(f"{prefix} level {level_index + 1} is malformed.")
                    continue
                parent_tf, child_tf = flow[level_index], flow[level_index + 1]
                role = "ENTRY" if len(flow) == 2 else "CONFIRMATION" if level_index == 0 else "PRECISE_ENTRY"
                ratio = int(TIMEFRAME_SECONDS[parent_tf]) // int(TIMEFRAME_SECONDS[child_tf])
                if (str(level.get("parent_timeframe", "")).upper(), str(level.get("child_timeframe", "")).upper(), str(level.get("child_role", "")).upper()) != (parent_tf, child_tf, role):
                    errors.append(f"{prefix} level {level_index + 1} does not match its timeframe role.")
                if _finite_int(level.get("expected_child_count_per_parent")) != ratio:
                    errors.append(f"{prefix} level {level_index + 1} has an invalid candle ratio.")
                values = [_finite_int(level.get(key)) for key in ("parent_candle_count", "selected_child_candle_count", "complete_parent_window_count", "partial_parent_window_count")]
                if any(value is None or value < 0 for value in values):
                    errors.append(f"{prefix} level {level_index + 1} has invalid window totals.")
                    continue
                parent_count, child_count, complete_count, partial_count = [int(value) for value in values]
                if complete_count + partial_count != parent_count or child_count > parent_count * ratio or normalized_counts[child_tf] != child_count:
                    errors.append(f"{prefix} level {level_index + 1} window totals are inconsistent.")
                if (level_index == 0 and parent_count != 1) or (previous_child_count is not None and parent_count != previous_child_count):
                    errors.append(f"{prefix} level {level_index + 1} is not nested under all selected parent candles.")
                previous_child_count = child_count
                window_total += parent_count
                incomplete_total += partial_count

            if _finite_int(scan.get("parent_child_window_count")) != window_total or _finite_int(scan.get("incomplete_parent_child_window_count")) != incomplete_total:
                errors.append(f"{prefix} hierarchy window totals are inconsistent.")
            if len(flow) > 1 and status != ("PARTIAL" if incomplete_total else "COMPLETE"):
                errors.append(f"{prefix} hierarchy status does not match its window totals.")


def validate_training_dataset(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate autonomous multi-output datasets, or delegate legacy datasets."""
    if not isinstance(dataset, Mapping):
        return {"valid": False, "errors": ["Dataset must be a mapping."], "warnings": []}
    if dataset.get("target") != AUTONOMOUS_DATASET_TARGET:
        return _validate_legacy_training_dataset(dataset)

    errors: List[str] = []
    warnings = list(dataset.get("warnings", [])) if isinstance(dataset.get("warnings"), Sequence) and not isinstance(dataset.get("warnings"), (str, bytes)) else []
    features = np.asarray(dataset.get("features", []), dtype=np.float32)
    actions = np.asarray(dataset.get("action_targets", dataset.get("targets", [])), dtype=np.int64).reshape(-1)
    prices = np.asarray(dataset.get("price_targets", []), dtype=np.float32)
    raw_prices = np.asarray(dataset.get("price_targets_raw", []), dtype=np.float64)
    masks = np.asarray(dataset.get("price_target_masks", []), dtype=np.bool_)
    weights = np.asarray(dataset.get("sample_weights", []), dtype=np.float32).reshape(-1)
    outcomes = np.asarray(dataset.get("outcome_targets", []), dtype=np.int64).reshape(-1)
    outcome_mask = np.asarray(dataset.get("outcome_mask", []), dtype=np.bool_).reshape(-1)

    if features.ndim != 2:
        errors.append("features must be a two-dimensional matrix.")
    if actions.ndim != 1:
        errors.append("action_targets must be one-dimensional.")
    if features.ndim == 2:
        feature_names = dataset.get("feature_names", [])
        if not isinstance(feature_names, Sequence) or isinstance(feature_names, (str, bytes)):
            errors.append("feature_names must be a sequence.")
        elif features.shape[1] != len(feature_names):
            errors.append("Feature matrix width does not match feature_names.")
        elif len(set(str(name) for name in feature_names)) != len(feature_names):
            errors.append("feature_names must be unique.")
        if not np.all(np.isfinite(features)):
            errors.append("Feature matrix contains NaN or infinity.")
    sample_count = int(actions.size)
    if features.ndim == 2 and features.shape[0] != sample_count:
        errors.append("Feature row count does not match action target count.")
    if prices.shape != (sample_count, 3):
        errors.append("price_targets must have shape (sample_count, 3).")
    elif not np.all(np.isfinite(prices)):
        errors.append("price_targets contains NaN or infinity.")
    if raw_prices.shape != (sample_count, 3):
        errors.append("price_targets_raw must have shape (sample_count, 3).")
    elif not np.all(np.isfinite(raw_prices)):
        errors.append("price_targets_raw contains NaN or infinity.")
    if masks.shape != (sample_count, 3):
        errors.append("price_target_masks must have shape (sample_count, 3).")
    if weights.shape != (sample_count,):
        errors.append("sample_weights must align with action targets.")
    elif not np.all(np.isfinite(weights)) or np.any(weights <= 0.0) or np.any(weights > 1.0):
        errors.append("sample_weights must be finite values in (0, 1].")
    if outcomes.shape != (sample_count,) or outcome_mask.shape != (sample_count,):
        errors.append("Outcome targets and masks must align with action targets.")
    elif not np.all(np.isin(outcomes, (AUTONOMOUS_OUTCOME_UNKNOWN, OUTCOME_SL_FIRST, OUTCOME_TP_FIRST))):
        errors.append("outcome_targets contains an unsupported value.")
    elif not np.array_equal(outcome_mask, outcomes != AUTONOMOUS_OUTCOME_UNKNOWN):
        errors.append("outcome_mask does not match outcome_targets.")

    if actions.size and not np.all(np.isin(actions, tuple(AUTONOMOUS_ACTION_TO_INDEX.values()))):
        errors.append("action_targets must contain only BUY=0 or SELL=1.")
    if dataset.get("model_target_schema") != AUTONOMOUS_DATASET_TARGET:
        errors.append("model_target_schema does not match the autonomous target schema.")

    sample_metadata = dataset.get("sample_metadata", [])
    label_metadata = dataset.get("label_metadata", [])
    if not isinstance(sample_metadata, Sequence) or isinstance(sample_metadata, (str, bytes)) or len(sample_metadata) != sample_count:
        errors.append("sample_metadata must align one-to-one with action targets.")
        sample_metadata = []
    if not isinstance(label_metadata, Sequence) or isinstance(label_metadata, (str, bytes)) or len(label_metadata) != sample_count:
        errors.append("label_metadata must align one-to-one with action targets.")
        label_metadata = []

    candidate_metadata = dataset.get("candidate_metadata", [])
    _validate_hierarchical_dataset_metadata(
        dataset,
        (("sample_metadata", sample_metadata), ("candidate_metadata", candidate_metadata)),
        errors,
    )

    for index in range(min(sample_count, len(sample_metadata), len(label_metadata))):
        sample = sample_metadata[index]
        label = label_metadata[index]
        if not isinstance(sample, Mapping) or not isinstance(label, Mapping):
            errors.append(f"Sample/label metadata row {index} must be a mapping.")
            continue
        decision_time = parse_timestamp(sample.get("decision_time"))
        cutoff = parse_timestamp(sample.get("feature_cutoff_time"))
        label_time = parse_timestamp(label.get("decision_time"))
        available_time = parse_timestamp(sample.get("label_available_at"))
        if decision_time is None or cutoff != decision_time or label_time != decision_time:
            errors.append(f"Sample/label metadata row {index} violates decision-time alignment.")
        if available_time is None or decision_time is None or available_time < decision_time:
            errors.append(f"Sample metadata row {index} has an invalid label_available_at.")
        close_map = sample.get("latest_closed_candle_close_time_by_timeframe", {})
        if isinstance(close_map, Mapping) and decision_time is not None:
            for timeframe, close_time in close_map.items():
                parsed_close = parse_timestamp(close_time)
                if parsed_close is not None and parsed_close > decision_time:
                    errors.append(f"Sample metadata row {index} contains a future {timeframe} feature candle.")
        try:
            action = int(actions[index])
        except (TypeError, ValueError, OverflowError):
            action = -1
        metadata_action = str(label.get("action_target", "")).strip().upper()
        expected_metadata_action = AUTONOMOUS_ACTION_TO_INDEX.get(metadata_action)
        if expected_metadata_action is None or expected_metadata_action != action:
            errors.append(f"Sample/label metadata row {index} has an action target/index mismatch.")
        if action == AUTONOMOUS_ACTION_TO_INDEX["BUY"]:
            if masks.shape == (sample_count, 3) and not np.all(masks[index]):
                errors.append(f"BUY sample {index} must have all price target masks enabled.")
            if prices.shape == (sample_count, 3):
                entry, stop, target = [float(value) for value in prices[index]]
                if not stop < entry < target:
                    errors.append(f"BUY sample {index} violates SL < ENTRY < TP.")
        elif action == AUTONOMOUS_ACTION_TO_INDEX["SELL"]:
            if masks.shape == (sample_count, 3) and not np.all(masks[index]):
                errors.append(f"SELL sample {index} must have all price target masks enabled.")
            if prices.shape == (sample_count, 3):
                entry, stop, target = [float(value) for value in prices[index]]
                if not target < entry < stop:
                    errors.append(f"SELL sample {index} violates TP < ENTRY < SL.")

    split = dataset.get("splits", {})
    if not isinstance(split, Mapping):
        errors.append("splits must be a mapping.")
        split = {}
    all_indices: List[int] = []
    normalized_splits: Dict[str, List[int]] = {}
    for name in ("train_indices", "validation_indices", "test_indices"):
        raw_indices = split.get(name, [])
        if not isinstance(raw_indices, Sequence) or isinstance(raw_indices, (str, bytes)):
            errors.append(f"splits.{name} must be a sequence.")
            raw_indices = []
        indices: List[int] = []
        for raw_index in raw_indices:
            parsed_index = _finite_int(raw_index)
            if parsed_index is None or parsed_index < 0 or parsed_index >= sample_count:
                errors.append(f"splits.{name} contains an invalid index.")
                continue
            indices.append(parsed_index)
            all_indices.append(parsed_index)
        normalized_splits[name] = indices
        split_times = [
            parse_timestamp(sample_metadata[index].get("decision_time"))
            for index in indices
            if index < len(sample_metadata) and isinstance(sample_metadata[index], Mapping)
        ]
        if split_times != sorted(split_times):
            errors.append(f"splits.{name} is not chronological.")
    if len(all_indices) != len(set(all_indices)):
        errors.append("Chronological split indices overlap.")
    if sample_count and not normalized_splits.get("train_indices"):
        errors.append("The chronological train split is empty.")
    if sample_count >= 3 and normalized_splits.get("validation_indices") and normalized_splits.get("test_indices"):
        val_start = min(int(sample_metadata[index]["decision_time"]) for index in normalized_splits["validation_indices"])
        test_start = min(int(sample_metadata[index]["decision_time"]) for index in normalized_splits["test_indices"])
        for index in normalized_splits["train_indices"]:
            known_at = parse_timestamp(sample_metadata[index].get("label_available_at"))
            if known_at is None or known_at >= val_start:
                errors.append(f"Training sample {index} was not purged before the validation boundary.")
        for index in normalized_splits["validation_indices"]:
            known_at = parse_timestamp(sample_metadata[index].get("label_available_at"))
            if known_at is None or known_at >= test_start:
                errors.append(f"Validation sample {index} was not purged before the test boundary.")

    if sample_count == 0:
        errors.append("No supervised autonomous samples are available.")
    unique_actions = set(int(value) for value in actions.tolist()) if actions.size else set()
    if sample_count and len(unique_actions) < 2:
        warnings.append("Only one action class is represented in the eligible dataset.")

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "sample_count": sample_count,
        "feature_count": int(features.shape[1]) if features.ndim == 2 else 0,
        "action_counts": {
            action: int(np.sum(actions == index))
            for action, index in AUTONOMOUS_ACTION_TO_INDEX.items()
        },
        "price_target_count": int(np.sum(np.all(masks, axis=1))) if masks.shape == (sample_count, 3) else 0,
        "outcome_target_count": int(np.sum(outcome_mask)) if outcome_mask.shape == (sample_count,) else 0,
    }


def make_negative_times(
    candles_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
    *,
    market: Optional[str] = None,
    setups: Optional[Sequence[Any]] = None,
    timeframe: Optional[str] = None,
    sample_every: int = DEFAULT_NEGATIVE_SAMPLE_EVERY,
    exclusion_seconds: int = DEFAULT_NEGATIVE_EXCLUSION_SECONDS,
    start_time: Any = None,
    end_time: Any = None,
) -> List[Dict[str, Any]]:
    """Create deterministic, unlabelled no-trade candidate timestamps."""
    step = _finite_int(sample_every)
    exclusion = _finite_int(exclusion_seconds)
    if step is None or step <= 0:
        raise DatasetValidationError("sample_every must be a positive integer.")
    if exclusion is None or exclusion < 0:
        raise DatasetValidationError("exclusion_seconds must be a non-negative integer.")

    candle_map = _normalize_autonomous_candle_map(candles_by_timeframe or {})
    selected_timeframe = _normalize_timeframe(timeframe)
    if selected_timeframe is None:
        available = [item for item in SUPPORTED_TIMEFRAMES if candle_map.get(item)]
        if not available:
            return []
        selected_timeframe = min(available, key=lambda item: TIMEFRAME_SECONDS[item])
    if selected_timeframe not in SUPPORTED_TIMEFRAMES:
        raise DatasetValidationError("timeframe is not supported by the active runtime.")

    begin = parse_timestamp(start_time)
    requested_end = parse_timestamp(end_time)
    positive_times: List[int] = []
    active_intervals: List[Tuple[int, int]] = []
    for item in setups or ():
        record = _record_dict(item)
        entry = _setup_entry_time(record)
        if entry is not None:
            positive_times.append(entry)
        trade_end_time = parse_timestamp(record.get("end_time"))
        if entry is not None and trade_end_time is not None and trade_end_time >= entry:
            active_intervals.append((entry, trade_end_time))

    duration = int(TIMEFRAME_SECONDS[selected_timeframe])
    candles = candle_map.get(selected_timeframe, [])
    output: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for index in range(0, len(candles), step):
        candle_time = _normalize_candle_time(candles[index])
        if candle_time is None:
            continue
        decision_time = candle_time + duration
        if begin is not None and decision_time < begin:
            continue
        if requested_end is not None and decision_time > requested_end:
            continue
        if decision_time in seen:
            continue
        seen.add(decision_time)
        if any(abs(decision_time - positive_time) <= exclusion for positive_time in positive_times):
            continue
        if any(start <= decision_time <= stop for start, stop in active_intervals):
            continue
        output.append({
            "market": str(market).strip().upper() if market else None,
            "timeframe": selected_timeframe,
            "decision_time": decision_time,
            "feature_cutoff_time": decision_time,
            "source_candle_time": candle_time,
            "sample_id": f"NO_TRADE:{str(market or 'MARKET').strip().upper()}:{decision_time}",
            "sample_type": "UNLABELLED_NO_TRADE_CONTEXT",
            "target": None,
            "action_target": None,
            "training_eligible": False,
            "exclusion_window_seconds": exclusion,
        })
    return output


def dataset_to_serializable(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert NumPy values recursively to JSON-compatible Python values."""
    if not isinstance(dataset, Mapping):
        raise TypeError("dataset must be a mapping.")

    def convert(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Mapping):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return [convert(item) for item in value]
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if is_dataclass(value):
            try:
                return convert(asdict(value))
            except (TypeError, ValueError):
                return str(value)
        return str(value)

    return {str(key): convert(value) for key, value in dataset.items()}


# ============================================================================
# PUBLIC EXPORTS
# ============================================================================

__all__ = [
    "DATASET_SCHEMA_VERSION",
    "FEATURE_SCHEMA_VERSION",
    "DATASET_TARGET",
    "FEATURE_NAMES",
    "FEATURE_COUNT",
    "LEGACY_FEATURE_NAMES",
    "LEGACY_FEATURE_COUNT",
    "AUTONOMOUS_FEATURE_NAMES",
    "AUTONOMOUS_FEATURE_COUNT",
    "AUTONOMOUS_FEATURE_SCHEMA_VERSION",
    "AUTONOMOUS_FEATURE_SCHEMA_KIND",
    "AUTONOMOUS_DATASET_SCHEMA_VERSION",
    "AUTONOMOUS_HIERARCHICAL_EXECUTION_SCHEMA_VERSION",
    "AUTONOMOUS_DATASET_TARGET",
    "AUTONOMOUS_PRICE_TARGET_UNITS",
    "AUTONOMOUS_RAW_PRICE_TARGET_UNITS",
    "AUTONOMOUS_ACTIONS",
    "AUTONOMOUS_ACTION_TO_INDEX",
    "AUTONOMOUS_INDEX_TO_ACTION",
    "AUTONOMOUS_PRICE_FIELDS",
    "AUTONOMOUS_OUTCOME_UNKNOWN",
    "PATTERN_HASH_BUCKETS",
    "EVENT_HASH_BUCKETS",
    "DatasetError",
    "DatasetValidationError",
    "DatasetDependencyError",
    "parse_timestamp",
    "build_training_dataset",
    "build_legacy_training_dataset",
    "make_negative_times",
    "validate_training_dataset",
    "dataset_to_serializable",
]
