"""Identity-isolated Learning setup normalization and point-in-time data assembly."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import copy
import importlib
import inspect
import json
import math
import re
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    from client import (
        ClientIdentity,
        get_learning_setups_path,
        normalize_market,
        resolve_identity,
    )
    from engine.settings import (
        SUPPORTED_TIMEFRAMES,
        TIMEFRAME_SECONDS,
    )
except ImportError:
    from ..client import (
        ClientIdentity,
        get_learning_setups_path,
        normalize_market,
        resolve_identity,
    )
    from .settings import (
        SUPPORTED_TIMEFRAMES,
        TIMEFRAME_SECONDS,
    )

try:
    from .timeframes import (
        TimeframeError,
        TimeframePlan,
        build_timeframe_plan_from_setups,
        select_child_candles,
        timeframe_candle_count,
    )
except ImportError:
    from engine.timeframes import (
        TimeframeError,
        TimeframePlan,
        build_timeframe_plan_from_setups,
        select_child_candles,
        timeframe_candle_count,
    )


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

DATA_BUNDLE_SCHEMA_VERSION = 4
DECISION_TIMELINE_SCHEMA_VERSION = 2
DEFAULT_NO_TRADE_SAMPLE_EVERY = 24
DEFAULT_NO_TRADE_EXCLUSION_SECONDS = 1800
_SAFE_FOLDER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VALID_ZONE_TYPES = frozenset({"SUPPORT", "RESISTANCE"})
_VALID_OUTCOMES = frozenset({"TP", "SL"})
RESOLUTION_TIMEFRAME_FIELD = "resolution_timeframe"
PREDICTION_TIME_FIELD = "predicted_at"
PREDICTED_PROBABILITY_FIELD = "predicted_probability_at_entry"
ACTUAL_OUTCOME_FIELD = "actual_outcome"
END_TIME_FIELD = "end_time"
DEFAULT_POINT_IN_TIME_CANDLE_LIMIT = 240

_PATTERN_INPUT_FIELDS = (
    "occurrence_id",
    "record_id",
    "market",
    "timeframe",
    "pattern_id",
    "variant_id",
    "occurrence_start",
    "occurrence_end",
    "recognized_at",
    "catalog_version",
    "geometry",
    "features",
)

_MARKET_EVENT_INPUT_FIELDS = (
    "event_id",
    "record_id",
    "market",
    "timeframe",
    "event_type",
    "event_time",
    "recognized_at",
    "features",
)

# ============================================================================
# ERRORS AND DATA TYPES
# ============================================================================

class DataBundleError(RuntimeError):
    """Raised when a requested data bundle cannot be assembled safely."""


@dataclass(frozen=True)
class Candle:
    """Normalized OHLCV candle with an opening-time Unix timestamp."""

    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible representation of the candle."""
        return {
            "time": self.time,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }


@dataclass
class ManualZone:
    """One user-drawn Support or Resistance zone from a Learning setup."""
 
    zone_id: Optional[Any]
    zone_type: str
    start_time: Optional[int]
    end_time: Optional[int]
    low: Optional[float]
    high: Optional[float]
    raw: Dict[str, Any] = field(default_factory=dict)
    validation_errors: List[str] = field(default_factory=list)


@dataclass
class UserSetup:
    """Normalized Learning setup with prediction metadata and labels kept separate."""

    id: int
    direction: str
    setup_timeframe: str
    entry_timeframe: str
    anchor_time: Optional[int]
    anchor_price: Optional[float]
    breakout_time: Optional[int]
    breakout: Optional[float]
    entry_candle_time: Optional[int]
    entry: Optional[float]
    sl: Optional[float]
    tp: Optional[float]
    rr_mode: Optional[str]
    resolution_timeframe: Optional[str]
    zones: List[ManualZone]
    trade_geometry: Dict[str, Any]
    raw: Dict[str, Any]
    validation_errors: List[str] = field(default_factory=list)
    prediction_time: Optional[int] = None
    predicted_probability_at_entry: Optional[float] = None
    end_time: Optional[int] = None
    actual_outcome: Optional[str] = None
    outcome_status: str = "UNKNOWN"
    label_validation_errors: List[str] = field(default_factory=list)
    trade_id: Optional[str] = None

    @property
    def decision_time(self) -> Optional[int]:
        """Return the point-in-time cutoff used for entry prediction features."""
        return (
            self.prediction_time
            if self.prediction_time is not None
            else self.entry_candle_time
        )

    @property
    def entry_time(self) -> Optional[int]:
        """Return the recorded trade entry time."""
        return self.entry_candle_time

    @property
    def is_valid(self) -> bool:
        """Return whether the setup contains valid input fields for alignment."""
        return not self.validation_errors

    @property
    def is_open(self) -> bool:
        return self.end_time is None

    @property
    def is_closed(self) -> bool:
        return self.end_time is not None

    @property
    def has_known_outcome(self) -> bool:
        return (
            self.actual_outcome in {"TP", "SL"}
            and self.end_time is not None
            and not self.label_validation_errors
        )


class _PhaseAProgress:
    """Report Phase A progress without allowing callback failures to stop preparation."""

    def __init__(
        self,
        callback: Optional[Callable[[int, str, str], None]],
    ) -> None:
        self.callback = callback
        self.started_at = time.perf_counter()
        self.last_progress = -1
        self.current_stage = "A0/8 START"

    def update(self, progress: float, stage: str, message: str) -> None:
        """Emit a monotonic overall progress value in the Phase A range (0-20)."""
        self.current_stage = str(stage)
        normalized = max(0, min(20, int(round(float(progress)))))
        if normalized <= self.last_progress:
            return

        self.last_progress = normalized
        if self.callback is None:
            return

        try:
            self.callback(
                normalized,
                f"Phase A | {self.current_stage}",
                str(message),
            )
        except Exception as error:
            print(
                f"[TRAIN][WARNING] Phase A progress callback failed: {error}",
                flush=True,
            )

    def update_fraction(
        self,
        start: float,
        end: float,
        current: int,
        total: int,
        stage: str,
        message: str,
    ) -> None:
        """Map a loop's progress into a small overall Phase A progress interval."""
        if total <= 0:
            self.update(end, stage, message)
            return
        fraction = max(0.0, min(1.0, float(current) / float(total)))
        self.update(float(start) + (float(end) - float(start)) * fraction, stage, message)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.perf_counter() - self.started_at)


# ============================================================================
# IDENTITY AND PATH HELPERS
# ============================================================================

def safe_market_folder(market: str) -> str:
    """Return the canonical market folder name."""
    normalized = str(normalize_market(market)).strip()
    if not normalized or not _SAFE_FOLDER_PATTERN.fullmatch(normalized):
        raise ValueError("Invalid market folder name.")
    return normalized


def safe_user_folder(user_id: Optional[str]) -> str:
    """Validate a customer identifier before it is used in a path."""
    if user_id is None:
        raise ValueError("user_id is required in WebMode.")

    value = str(user_id).strip()
    if not value or not _SAFE_FOLDER_PATTERN.fullmatch(value):
        raise ValueError("Invalid user_id.")
    return value


def _identity_to_dict(identity: ClientIdentity) -> Dict[str, str]:
    """Return the four identity dimensions in a stable dictionary."""
    if hasattr(identity, "as_dict") and callable(identity.as_dict):
        payload = identity.as_dict()
    else:
        payload = {
            "user_id": getattr(identity, "user_id", None),
            "market": getattr(identity, "market", None),
            "strategy_id": getattr(identity, "strategy_id", None),
            "tradingbot_id": getattr(identity, "tradingbot_id", None),
        }

    required_fields = ("user_id", "market", "strategy_id", "tradingbot_id")
    normalized: Dict[str, str] = {}
    for field_name in required_fields:
        value = payload.get(field_name)
        if value is None or not str(value).strip():
            raise ValueError(f"Identity is missing {field_name}.")
        normalized[field_name] = str(value).strip()
    normalized["market"] = safe_market_folder(normalized["market"])
    return normalized


def _resolve_ai_identity(
    market: str,
    identity: Optional[ClientIdentity] = None,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> ClientIdentity:
    """Resolve and validate the exact customer, market, strategy and bot identity."""
    normalized_market = normalize_market(market)

    if identity is not None:
        if not isinstance(identity, ClientIdentity):
            raise TypeError("identity must be a ClientIdentity instance.")
        identity_market = normalize_market(identity.market)
        if identity_market != normalized_market:
            raise ValueError(
                f"Identity market {identity_market} does not match "
                f"requested market {normalized_market}."
            )
        _identity_to_dict(identity)
        return identity

    resolved = resolve_identity(
        market=normalized_market,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    _identity_to_dict(resolved)
    return resolved


def setup_path(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
) -> Path:
    """Return the Learning setup JSON path for one exact TradingBot identity."""
    resolved = _resolve_ai_identity(
        market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    return Path(get_learning_setups_path(resolved))


# ============================================================================
# VALUE AND TIMESTAMP NORMALIZATION
# ============================================================================

def to_float(value: Any) -> Optional[float]:
    """Convert a value to a finite float, returning None for invalid values."""
    if value is None or isinstance(value, bool):
        return None

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return number if math.isfinite(number) else None


def parse_timestamp(value: Any) -> Optional[int]:
    """Convert Unix, millisecond, datetime or ISO-8601 values into UTC seconds."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, datetime):
        parsed = value
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        try:
            return int(parsed.astimezone(timezone.utc).timestamp())
        except (OverflowError, OSError, ValueError):
            return None

    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        if abs(number) > 10_000_000_000:
            number /= 1000.0
        return int(number)

    text = str(value).strip()
    if not text:
        return None

    numeric_text = text.replace(",", "")
    try:
        number = float(numeric_text)
        if math.isfinite(number):
            if abs(number) > 10_000_000_000:
                number /= 1000.0
            return int(number)
    except (TypeError, ValueError, OverflowError):
        pass

    normalized = text.replace(" UTC", "+00:00")
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return int(parsed.astimezone(timezone.utc).timestamp())
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _strip_legacy_focus_fields(value: Any) -> Any:
    """Remove retired Focus 1/2 fields from a deep in-memory copy."""
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for key, child in value.items():
            normalized_key = re.sub(r"[^a-z0-9]", "", str(key).lower())
            if normalized_key.startswith(("focus1", "focus2")):
                continue
            cleaned[key] = _strip_legacy_focus_fields(child)
        return cleaned

    if isinstance(value, list):
        return [_strip_legacy_focus_fields(item) for item in value]

    if isinstance(value, tuple):
        return tuple(_strip_legacy_focus_fields(item) for item in value)

    return copy.deepcopy(value)


def _parse_id(value: Any, fallback: int) -> Tuple[int, bool]:
    """Parse a stable integer setup ID and report whether the value was valid."""
    if isinstance(value, bool):
        return fallback, False

    if isinstance(value, str) and not value.strip().isdigit():
        return fallback, False

    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return fallback, False

    if isinstance(value, float) and not value.is_integer():
        return fallback, False
    if parsed <= 0:
        return fallback, False
    return parsed, True


def _normalize_timeframe(value: Any, field_name: str, errors: List[str]) -> str:
    """Normalize a timeframe and record values unsupported in the current mode."""
    normalized = str(value or "").strip().upper()
    if not normalized:
        errors.append(f"Missing {field_name}.")
        return ""

    if normalized not in SUPPORTED_TIMEFRAMES:
        errors.append(
            f"Unsupported {field_name} '{normalized}' for the current runtime mode."
        )
    return normalized


def _first_timestamp(source: Mapping[str, Any], field_names: Sequence[str]) -> Optional[int]:
    """Return the first valid timestamp from an ordered set of object fields."""
    for field_name in field_names:
        timestamp = parse_timestamp(source.get(field_name))
        if timestamp is not None:
            return timestamp
    return None


def _normalize_probability(value: Any) -> Optional[float]:
    """Normalize a probability supplied as a fraction or a percentage."""
    number = to_float(value)
    if number is None:
        return None
    if 1.0 < number <= 100.0:
        number /= 100.0
    if not 0.0 <= number <= 1.0:
        return None
    return number


def _normalize_outcome(value: Any) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, str):
        normalized = value.strip().upper()

        aliases = {
            "TP": "TP",
            "TP_FIRST": "TP",
            "TP BEFORE SL": "TP",
            "TP_BEFORE_SL": "TP",
            "SL": "SL",
            "SL_FIRST": "SL",
            "SL BEFORE TP": "SL",
            "SL_BEFORE_TP": "SL",
            "AMBIGUOUS": None,
            "UNRESOLVED": None,
            "NULL": None,
            "NONE": None,
        }

        return aliases.get(normalized)

    if isinstance(value, (int, float)) and value in (0, 1):
        return "TP" if value == 1 else "SL"

    return None


def _normalize_trade_status(value: Any) -> str:
    """Normalize a trade lifecycle status without inferring a binary label."""
    normalized = str(value or "").strip().upper().replace("-", "_").replace(" ", "_")
    if "AMBIGUOUS" in normalized or "UNRESOLVED" in normalized:
        return "AMBIGUOUS"
    if normalized in {"CLOSED", "CLOSE", "EXITED", "FINISHED"}:
        return "CLOSED_UNLABELLED"
    if normalized in {"OPEN", "ACTIVE", "PENDING"}:
        return "OPEN"
    return "UNKNOWN"


# ============================================================================
# CANDLE NORMALIZATION AND POINT-IN-TIME SLICING
# ============================================================================

def _read_object_field(value: Any, field_name: str, default: Any = None) -> Any:
    """Read one field from either a mapping or an attribute-based object."""
    if isinstance(value, Mapping):
        return value.get(field_name, default)
    return getattr(value, field_name, default)


def _normalize_candle(value: Any) -> Optional[Candle]:
    """Convert a mapping or Candle-like object into a validated candle."""
    timestamp = parse_timestamp(_read_object_field(value, "time"))
    open_value = to_float(_read_object_field(value, "open"))
    high_value = to_float(_read_object_field(value, "high"))
    low_value = to_float(_read_object_field(value, "low"))
    close_value = to_float(_read_object_field(value, "close"))
    volume_value = to_float(_read_object_field(value, "volume", 0.0))

    if None in (timestamp, open_value, high_value, low_value, close_value):
        return None
    if high_value < max(open_value, close_value, low_value):
        return None
    if low_value > min(open_value, close_value, high_value):
        return None
    if volume_value is None or volume_value < 0.0:
        volume_value = 0.0

    return Candle(
        time=int(timestamp),
        open=float(open_value),
        high=float(high_value),
        low=float(low_value),
        close=float(close_value),
        volume=float(volume_value),
    )


def normalize_candles(
    candles: Iterable[Any],
) -> Tuple[List[Candle], Dict[str, int]]:
    """Normalize, sort and de-duplicate candle rows by their opening timestamp."""
    candles_by_time: Dict[int, Candle] = {}
    invalid_count = 0
    duplicate_count = 0

    for raw_candle in candles or []:
        candle = _normalize_candle(raw_candle)
        if candle is None:
            invalid_count += 1
            continue
        if candle.time in candles_by_time:
            duplicate_count += 1
        candles_by_time[candle.time] = candle

    ordered = [candles_by_time[timestamp] for timestamp in sorted(candles_by_time)]
    return ordered, {
        "invalid_candle_count": invalid_count,
        "duplicate_candle_count": duplicate_count,
    }


def candles_available_at(
    candles: Sequence[Candle],
    timeframe: str,
    decision_time: Optional[int],
    *,
    max_count: Optional[int] = DEFAULT_POINT_IN_TIME_CANDLE_LIMIT,
) -> List[Candle]:
    """Return only candles fully closed by the decision timestamp."""
    normalized_timeframe = str(timeframe).strip().upper()
    if normalized_timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe: {normalized_timeframe}.")
    if decision_time is None:
        return []

    duration = int(TIMEFRAME_SECONDS[normalized_timeframe])
    ordered, _ = normalize_candles(candles)
    close_times = [candle.time + duration for candle in ordered]
    last_index = bisect_right(close_times, int(decision_time))
    if last_index <= 0:
        return []

    selected = ordered[:last_index]
    if max_count is not None:
        count = int(max_count)
        if count <= 0:
            return []
        selected = selected[-count:]
    return selected


def _candle_coverage(candles: Sequence[Candle]) -> Dict[str, Any]:
    """Return the first and last opening timestamps in a normalized archive."""
    if not candles:
        return {
            "candle_count": 0,
            "first_candle_time": None,
            "last_candle_time": None,
        }
    return {
        "candle_count": len(candles),
        "first_candle_time": candles[0].time,
        "last_candle_time": candles[-1].time,
    }


# ============================================================================
# LEARNING SETUP NORMALIZATION
# ============================================================================

def _geometry_item(
    trade_geometry: Mapping[str, Any],
    key: str,
) -> Dict[str, Any]:
    """Return one named trade-geometry object when it is a mapping."""
    value = trade_geometry.get(key)
    return dict(value) if isinstance(value, Mapping) else {}


def _first_price(
    item: Mapping[str, Any],
    geometry: Mapping[str, Any],
    field_name: str,
) -> Optional[float]:
    """Read a trade price from the setup root, then its geometry object."""
    value = to_float(item.get(field_name))
    if value is not None:
        return value
    return to_float(geometry.get("price"))


def _normalize_manual_zone(
    id: int,
    raw_zone: Mapping[str, Any],
    zone_index: int,
) -> ManualZone:
    """Normalize one user-drawn Support or Resistance zone."""
    errors: List[str] = []
    zone_type = str(raw_zone.get("type", raw_zone.get("zone_type", ""))).strip().upper()

    if zone_type not in _VALID_ZONE_TYPES:
        errors.append(
            f"Zone {zone_index} has unsupported type '{zone_type or 'EMPTY'}'."
        )

    geometry_value = raw_zone.get("geometry")
    geometry = dict(geometry_value) if isinstance(geometry_value, Mapping) else dict(raw_zone)

    start_time = _first_timestamp(
        geometry,
        ("start_time", "start", "from_time", "time_start"),
    )
    end_time = _first_timestamp(
        geometry,
        ("end_time", "end", "to_time", "time_end"),
    )
    low = to_float(geometry.get("low", geometry.get("price_low")))
    high = to_float(geometry.get("high", geometry.get("price_high")))

    if low is None or high is None:
        errors.append(f"Zone {zone_index} is missing valid low/high prices.")
    elif low > high:
        errors.append(f"Zone {zone_index} has low greater than high.")

    if start_time is None or end_time is None:
        errors.append(f"Zone {zone_index} is missing valid start/end times.")
    elif start_time > end_time:
        errors.append(f"Zone {zone_index} has start_time after end_time.")

    return ManualZone(
        zone_id=raw_zone.get("id", raw_zone.get("number", zone_index)),
        zone_type=zone_type,
        start_time=start_time,
        end_time=end_time,
        low=low,
        high=high,
        raw=_strip_legacy_focus_fields(dict(raw_zone)),
        validation_errors=errors,
    )


def _extract_end_time(item: Mapping[str, Any]) -> Optional[int]:
    return _first_timestamp(item, (END_TIME_FIELD,))

def normalize_learning_setup(
    item: Dict[str, Any],
    index: int,
) -> UserSetup:
    """Convert one raw JSON setup into a normalized record with isolated labels."""
    if not isinstance(item, Mapping):
        raise TypeError(f"Learning setup at index {index} must be an object.")

    errors: List[str] = []
    label_errors: List[str] = []

    id, valid_id = _parse_id(item.get("id", index), index)
    if not valid_id:
        errors.append(f"Setup at index {index} has an invalid id.")

    direction_value = str(item.get("direction", "")).strip().upper()
    if direction_value in {"BUY", "LONG"}:
        direction = "LONG"
    elif direction_value in {"SELL", "SHORT"}:
        direction = "SHORT"
    else:
        direction = direction_value
        errors.append(
            f"Setup {id} has an unsupported direction '{direction or 'EMPTY'}'."
        )

    setup_timeframe = _normalize_timeframe(
        item.get("setup_timeframe"),
        "setup_timeframe",
        errors,
    )
    entry_timeframe = _normalize_timeframe(
        item.get("entry_timeframe"),
        "entry_timeframe",
        errors,
    )

    anchor_value = item.get("anchor")
    anchor = dict(anchor_value) if isinstance(anchor_value, Mapping) else {}

    geometry_value = item.get("trade_geometry")
    trade_geometry = dict(geometry_value) if isinstance(geometry_value, Mapping) else {}
    breakout_geometry = _geometry_item(trade_geometry, "breakout")
    entry_geometry = _geometry_item(trade_geometry, "entry")
    sl_geometry = _geometry_item(trade_geometry, "sl")
    tp_geometry = _geometry_item(trade_geometry, "tp")

    entry_candle_time = _first_timestamp(
        item,
        ("entry_candle", "entry_candle_time", "entry_time", "opened_at"),
    )
    if entry_candle_time is None:
        entry_candle_time = _first_timestamp(
            entry_geometry,
            ("time", "timestamp", "candle_time"),
        )

    if entry_candle_time is None:
        errors.append(
            f"Setup {id} is missing a valid entry timestamp. "
            "Anchor time is not used as a substitute for entry time."
        )

    anchor_time = _first_timestamp(item, ("anchor_time",))
    if anchor_time is None:
        anchor_time = _first_timestamp(anchor, ("time", "timestamp"))

    breakout_time = _first_timestamp(item, ("breakout_time",))
    if breakout_time is None:
        breakout_time = _first_timestamp(
            breakout_geometry,
            ("time", "timestamp", "candle_time"),
        )

    breakout = _first_price(item, breakout_geometry, "breakout")
    entry = _first_price(item, entry_geometry, "entry")
    sl = _first_price(item, sl_geometry, "sl")
    tp = _first_price(item, tp_geometry, "tp")

    for field_name, field_value in (("entry", entry), ("sl", sl), ("tp", tp)):
        if field_value is None:
            errors.append(f"Setup {id} is missing a valid {field_name} price.")

    zones_value = item.get("zones", [])
    if zones_value is None:
        zones_value = []
    if not isinstance(zones_value, list):
        errors.append(f"Setup {id} has a zones value that is not a list.")
        zones_value = []

    zones: List[ManualZone] = []
    for zone_index, raw_zone in enumerate(zones_value, start=1):
        if not isinstance(raw_zone, Mapping):
            errors.append(f"Setup {id} zone {zone_index} is not an object.")
            continue
        zone = _normalize_manual_zone(id, raw_zone, zone_index)
        zones.append(zone)
        errors.extend(
            f"Setup {id}: {message}"
            for message in zone.validation_errors
        )

    resolution_value = item.get(RESOLUTION_TIMEFRAME_FIELD)
    if resolution_value in (None, ""):
        resolution_value = trade_geometry.get(RESOLUTION_TIMEFRAME_FIELD)

    resolution_timeframe: Optional[str] = None
    if resolution_value not in (None, ""):
        resolution_timeframe = str(resolution_value).strip().upper()
        if resolution_timeframe not in SUPPORTED_TIMEFRAMES:
            errors.append(
                f"Setup {id} has unsupported {RESOLUTION_TIMEFRAME_FIELD} "
                f"'{resolution_timeframe}'."
            )

    prediction_time = _first_timestamp(
        item,
        ("predicted_at", "prediction_time", "prediction_timestamp"),
    )
    probability_value = item.get(PREDICTED_PROBABILITY_FIELD)
    if probability_value is None:
        probability_value = item.get("predicted_probability", item.get("probability_at_entry"))
    probability = _normalize_probability(probability_value)
    if probability_value is not None and probability is None:
        errors.append(
            f"Setup {id} has an invalid entry probability; expected 0-1 or 0-100."
        )
    if prediction_time is not None and entry_candle_time is not None:
        if prediction_time > entry_candle_time:
            errors.append(
                f"Setup {id} has predicted_at later than its entry time."
            )

    end_time = _extract_end_time(item)
    outcome_value = item.get(ACTUAL_OUTCOME_FIELD)
    actual_outcome = _normalize_outcome(outcome_value)

    explicit_status = _normalize_trade_status(
        item.get("outcome_status", item.get("trade_status", item.get("status")))
    )

    null_outcome_values = {
        "",
        "NULL",
        "NONE",
        "AMBIGUOUS",
        "UNRESOLVED",
    }

    is_null_outcome = (
        outcome_value is None
        or (
            isinstance(outcome_value, str)
            and outcome_value.strip().upper() in null_outcome_values
        )
    )

    if not is_null_outcome and actual_outcome is None:
        label_errors.append(
            "The stored outcome must be TP, SL or NULL."
        )

    if actual_outcome is not None and end_time is None:
        label_errors.append(
            "An actual outcome is present without end_time."
        )

    if entry_candle_time is not None and end_time is not None:
        if end_time < entry_candle_time:
            label_errors.append(
                "Trade end_time precedes its entry time."
            )


    if label_errors:
        actual_outcome = None

    if actual_outcome == "AMBIGUOUS":
        outcome_status = "AMBIGUOUS"
    elif actual_outcome in {"TP", "SL"} and not label_errors:
        outcome_status = "CLOSED_LABELLED"
    elif end_time is not None:
        outcome_status = "CLOSED_UNLABELLED"
    elif explicit_status == "OPEN" or entry_candle_time is not None:
        outcome_status = "OPEN"
    else:
        outcome_status = explicit_status

    sanitized_item = _strip_legacy_focus_fields(dict(item))
    sanitized_geometry = sanitized_item.get("trade_geometry", {})
    if not isinstance(sanitized_geometry, dict):
        sanitized_geometry = {}
    

    return UserSetup(
        id=id,
        direction=direction,
        setup_timeframe=setup_timeframe,
        entry_timeframe=entry_timeframe,
        anchor_time=anchor_time,
        anchor_price=to_float(anchor.get("price", item.get("anchor_price"))),
        breakout_time=breakout_time,
        breakout=breakout,
        entry_candle_time=entry_candle_time,
        entry=entry,
        sl=sl,
        tp=tp,
        rr_mode=(
            str(item.get("rr_mode")).strip().upper()
            if item.get("rr_mode") is not None
            else None
        ),
        resolution_timeframe=resolution_timeframe,
        zones=zones,
        trade_geometry=copy.deepcopy(sanitized_geometry),
        raw=sanitized_item,
        validation_errors=errors,
        prediction_time=prediction_time,
        predicted_probability_at_entry=probability,
        end_time=end_time,
        actual_outcome=actual_outcome,
        outcome_status=outcome_status,
        label_validation_errors=label_errors,
    )


def normalize_learning_setups(records: Sequence[Mapping[str, Any]]) -> List[UserSetup]:
    """Normalize a complete setup list and flag duplicate identifiers."""
    normalized = [
        normalize_learning_setup(item, index)
        for index, item in enumerate(records, start=1)
    ]
    seen: Dict[int, int] = {}
    for index, setup in enumerate(normalized, start=1):
        if setup.id != index:
            setup.validation_errors.append(
                f"Setup id {setup.id} does not match archive position {index}."
            )
        if setup.id in seen:
            previous_index = seen[setup.id]
            message = f"Duplicate setup id {setup.id} at indexes {previous_index} and {index}."
            setup.validation_errors.append(message)
            normalized[previous_index - 1].validation_errors.append(message)
        else:
            seen[setup.id] = index

    return normalized


def setup_time(setup: UserSetup) -> Optional[int]:
    """Return the recorded entry timestamp for one setup."""
    return setup.entry_candle_time


# ============================================================================
# LEARNING SETUP FILE ACCESS
# ============================================================================

def load_learning_setup_records(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
) -> List[Dict[str, Any]]:
    """Load raw setup records for one TradingBot without dropping supported fields."""
    resolved = _resolve_ai_identity(
        market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    path = Path(get_learning_setups_path(resolved)).expanduser().resolve()
    print(f"[SPECTLINE] Training setup archive: {path}")

    if not path.is_file():
        raise FileNotFoundError(f"Learning setup file was not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file_object:
            raw_data = json.load(file_object)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Learning setup JSON is malformed at line {error.lineno}, "
            f"column {error.colno}: {path}"
        ) from error
    except OSError as error:
        raise OSError(f"Could not read Learning setups from {path}: {error}") from error

    if not isinstance(raw_data, list):
        raise ValueError(f"Learning setup file must contain a JSON list: {path}")

    malformed_indexes = [
        index
        for index, item in enumerate(raw_data, start=1)
        if not isinstance(item, dict)
    ]
    if malformed_indexes:
        raise ValueError(
            "Learning setup file contains non-object entries at indexes: "
            + ", ".join(str(index) for index in malformed_indexes)
        )

    return _strip_legacy_focus_fields(raw_data)


def load_learning_setups(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
) -> List[UserSetup]:
    """Load and normalize every setup for one exact customer and TradingBot."""
    raw_records = load_learning_setup_records(
        market,
        user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
        identity=identity,
    )
    return normalize_learning_setups(raw_records)


# ============================================================================
# SETUP MATCHING AND FEATURE INPUT PREPARATION
# ============================================================================

def closest_setup(
    setup_times: Sequence[int],
    target_time: int,
    tolerance: int,
) -> Optional[int]:
    """Return the index of the closest setup within a non-negative tolerance."""
    resolved_tolerance = int(tolerance)
    if resolved_tolerance < 0:
        raise ValueError("tolerance cannot be negative.")

    best_index: Optional[int] = None
    best_distance: Optional[int] = None
    for index, setup_timestamp in enumerate(setup_times):
        distance = abs(int(setup_timestamp) - int(target_time))
        if distance > resolved_tolerance:
            continue
        if best_distance is None or distance < best_distance:
            best_index = index
            best_distance = distance
    return best_index


def collect_required_timeframes(setups: Sequence[UserSetup]) -> List[str]:
    """Collect unique supported timeframes in coarse-to-fine order."""
    required = {
        str(timeframe).strip().upper()
        for setup in setups
        for timeframe in (
            setup.setup_timeframe,
            setup.entry_timeframe,
            setup.resolution_timeframe,
        )
        if timeframe and str(timeframe).strip().upper() in TIMEFRAME_SECONDS
    }
    return sorted(
        required,
        key=lambda timeframe: int(TIMEFRAME_SECONDS[timeframe]),
        reverse=True,
    )


def extract_manual_levels(
    setups: Sequence[UserSetup],
) -> Dict[int, List[Dict[str, Any]]]:
    """Group each manually drawn Support and Resistance zone by setup ID."""
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for setup in setups:
        levels: List[Dict[str, Any]] = []
        for zone in setup.zones:
            levels.append(
                {                
                    "zone_id": zone.zone_id,
                    "type": zone.zone_type,
                    "start_time": zone.start_time,
                    "end_time": zone.end_time,
                    "low": zone.low,
                    "high": zone.high,
                    "validation_errors": list(zone.validation_errors),
                }
            )
        grouped[setup.id] = levels
    return grouped


def setup_input_record(setup: UserSetup) -> Dict[str, Any]:
    """Build a setup feature record that excludes prediction and future outcome data."""
    zones = [
        {
            "zone_id": zone.zone_id,
            "type": zone.zone_type,
            "start_time": zone.start_time,
            "end_time": zone.end_time,
            "low": zone.low,
            "high": zone.high,
        }
        for zone in setup.zones
        if not zone.validation_errors
    ]
    return {
        "direction": setup.direction,
        "setup_timeframe": setup.setup_timeframe,
        "entry_timeframe": setup.entry_timeframe,
        "resolution_timeframe": setup.resolution_timeframe,
        "decision_time": setup.decision_time,
        "entry_time": setup.entry_candle_time,
        "anchor_time": setup.anchor_time,
        "anchor_price": setup.anchor_price,
        "breakout_time": setup.breakout_time,
        "breakout": setup.breakout,
        "entry": setup.entry,
        "sl": setup.sl,
        "tp": setup.tp,
        "rr_mode": setup.rr_mode,
        "zones": zones,
    }


def setup_prediction_record(setup: UserSetup) -> Optional[Dict[str, Any]]:
    """Build a separate prediction record without mixing it into feature inputs."""
    if (
        setup.predicted_probability_at_entry is None
        or setup.prediction_time is None
        or setup.entry_candle_time is None
        or setup.prediction_time > setup.entry_candle_time
    ):
        return None
    return {
        "id": setup.id,
        "entry_time": setup.entry_candle_time,
        "predicted_at": setup.prediction_time,
        "predicted_probability_at_entry": setup.predicted_probability_at_entry,
    }


def setup_result_record(
    setup: UserSetup,
    market: str,
) -> Optional[Dict[str, Any]]:
    if (
        setup.end_time is None
        or setup.actual_outcome not in _VALID_OUTCOMES
        or setup.entry_candle_time is None
    ):
        return None

    return {
        "id": setup.id,
        "market": market,
        "entry_time": setup.entry_candle_time,
        "end_time": setup.end_time,
        "actual_outcome": setup.actual_outcome,
    }

def select_required_timeframes(setups_or_timeframes: Iterable[Any]) -> List[str]:
    """Compatibility helper for normalized setups, dictionaries or timeframe strings."""
    requested: set[str] = set()
    values = (setups_or_timeframes,) if isinstance(setups_or_timeframes, str) else setups_or_timeframes

    for item in values:
        if isinstance(item, str):
            candidates = (item,)
        else:
            candidates = (
                _read_object_field(item, "setup_timeframe"),
                _read_object_field(item, "entry_timeframe"),
                _read_object_field(item, "resolution_timeframe"),
            )
        for value in candidates:
            if value is None:
                continue
            timeframe = str(value).strip().upper()
            if timeframe in SUPPORTED_TIMEFRAMES:
                requested.add(timeframe)

    return sorted(
        requested,
        key=lambda timeframe: int(TIMEFRAME_SECONDS[timeframe]),
        reverse=True,
    )


def _select_decision_timeframe(
    candles_by_timeframe: Mapping[str, Sequence[Candle]],
    preferred_timeframe: Optional[str] = None,
) -> Optional[str]:
    """Select the chart timeframe used to enumerate autonomous decisions."""
    if preferred_timeframe is not None:
        normalized = str(preferred_timeframe).strip().upper()
        if normalized not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported decision timeframe '{normalized}' for the current runtime."
            )
        if not candles_by_timeframe.get(normalized):
            raise DataBundleError(
                f"No historical candles are available for decision timeframe {normalized}."
            )
        return normalized

    available = [
        timeframe
        for timeframe in SUPPORTED_TIMEFRAMES
        if candles_by_timeframe.get(timeframe)
    ]
    if not available:
        return None

    return max(
        available,
        key=lambda timeframe: (
            int(TIMEFRAME_SECONDS[timeframe]),
            -SUPPORTED_TIMEFRAMES.index(timeframe),
        ),
    )


def _build_decision_timeline(
    candles_by_timeframe: Mapping[str, Sequence[Candle]],
    setups: Sequence[UserSetup],
    decision_timeframe: Optional[str],
    *,
    progress: Optional[_PhaseAProgress] = None,
) -> List[Dict[str, Any]]:
    """Create chronological decision timestamps without copying future candles."""
    if decision_timeframe is None:
        return []

    duration = int(TIMEFRAME_SECONDS[decision_timeframe])
    source_candles = list(candles_by_timeframe.get(decision_timeframe, []))
    source_close_times = [int(candle.time) + duration for candle in source_candles]
    points: Dict[int, Dict[str, Any]] = {}

    for index, candle in enumerate(source_candles):
        decision_time = int(candle.time) + duration
        points[decision_time] = {
            "decision_time": decision_time,
            "source_timeframe": decision_timeframe,
            "source_candle_time": int(candle.time),
            "source_candle_index": index,
            "sample_origin": "HISTORICAL_CANDLE_CLOSE",
            "manual_setup_ids": [],
        }
        if progress is not None and (index == len(source_candles) - 1 or index % 256 == 0):
            progress.update_fraction(
                6.0,
                6.8,
                index + 1,
                len(source_candles),
                "A3/8 DECISION TIMELINE",
                f"Indexing decision candles: {index + 1}/{len(source_candles)}.",
            )

    last_market_time = source_close_times[-1] if source_close_times else None

    for setup_index, setup in enumerate(setups):
        decision_time = setup.decision_time
        if decision_time is None:
            continue
        decision_time = int(decision_time)
        if last_market_time is not None and decision_time > last_market_time:
            continue

        point = points.get(decision_time)
        if point is None:
            base_index = bisect_right(source_close_times, decision_time) - 1
            source_candle_time = (
                int(source_candles[base_index].time)
                if base_index >= 0
                else None
            )
            point = {
                "decision_time": decision_time,
                "source_timeframe": decision_timeframe,
                "source_candle_time": source_candle_time,
                "source_candle_index": base_index if base_index >= 0 else None,
                "sample_origin": "MANUAL_SETUP_DECISION",
                "manual_setup_ids": [],
            }
            points[decision_time] = point

        point["manual_setup_ids"].append(int(setup.id))
        if progress is not None and (setup_index == len(setups) - 1 or setup_index % 64 == 0):
            progress.update_fraction(
                6.8,
                7.4,
                setup_index + 1,
                len(setups),
                "A3/8 DECISION TIMELINE",
                f"Aligning Learning trades: {setup_index + 1}/{len(setups)}.",
            )

    timeline: List[Dict[str, Any]] = []
    sorted_decision_times = sorted(points)
    for point_index, decision_time in enumerate(sorted_decision_times):
        point = points[decision_time]
        setup_ids = sorted(set(int(value) for value in point["manual_setup_ids"]))
        source_candle_time = point.get("source_candle_time")
        available_base_count = bisect_right(source_close_times, decision_time)
        timeline.append(
            {
                "decision_time": int(decision_time),
                "feature_cutoff_time": int(decision_time),
                "source_timeframe": decision_timeframe,
                "source_candle_time": source_candle_time,
                "source_candle_index": point.get("source_candle_index"),
                "sample_origin": point["sample_origin"],
                "sample_type": "MANUAL_TRADE" if setup_ids else "MARKET_CONTEXT",
                "manual_setup_ids": setup_ids,
                "has_manual_trade": bool(setup_ids),
                "available_source_candle_count": int(available_base_count),
                "has_closed_source_candle": bool(available_base_count),
                "point_in_time_policy": "CLOSED_CANDLES_ONLY",
            }
        )
        if progress is not None and (
            point_index == len(sorted_decision_times) - 1 or point_index % 512 == 0
        ):
            progress.update_fraction(
                7.4,
                8.0,
                point_index + 1,
                len(sorted_decision_times),
                "A3/8 DECISION TIMELINE",
                f"Finalizing chronological timeline: {point_index + 1}/{len(sorted_decision_times)}.",
            )

    return timeline


def _build_coarse_to_fine_windows(
    timeframe_plan: TimeframePlan,
    candles_by_timeframe: Mapping[str, Sequence[Candle]],
    decision_timeline: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Attach compact child-candle index windows to every decision point.

    Each child range points into the full normalized candle archive. Candle
    rows are not copied into the timeline, keeping the stored bundle compact.
    Only child candles fully closed by the decision cutoff are included.
    """
    flow = tuple(timeframe_plan.flow)
    candle_archives = {
        timeframe: list(candles_by_timeframe.get(timeframe, []))
        for timeframe in flow
    }
    open_times = {
        timeframe: [int(candle.time) for candle in candle_archives[timeframe]]
        for timeframe in flow
    }

    complete_points = 0
    partial_points = 0
    points_without_parent = 0
    total_windows = 0
    incomplete_windows = 0

    for point in decision_timeline:
        decision_time = parse_timestamp(point.get("decision_time"))
        setup_candle_time = parse_timestamp(point.get("source_candle_time"))
        setup_archive = candle_archives.get(timeframe_plan.setup_timeframe, [])
        setup_times = open_times.get(timeframe_plan.setup_timeframe, [])

        setup_index: Optional[int] = None
        raw_setup_index = point.get("source_candle_index")
        try:
            candidate_index = int(raw_setup_index)
        except (TypeError, ValueError, OverflowError):
            candidate_index = -1

        if (
            setup_candle_time is not None
            and 0 <= candidate_index < len(setup_archive)
            and int(setup_archive[candidate_index].time) == setup_candle_time
        ):
            setup_index = candidate_index
        elif setup_candle_time is not None:
            candidate_index = bisect_left(setup_times, setup_candle_time)
            if candidate_index < len(setup_times) and setup_times[candidate_index] == setup_candle_time:
                setup_index = candidate_index

        level_records: List[Dict[str, Any]] = []
        if len(flow) > 1:
            parent_refs: List[Tuple[int, int]] = (
                [(setup_candle_time, setup_index)]
                if setup_index is not None and setup_candle_time is not None and decision_time is not None
                else []
            )

            for level_index, (parent_timeframe, child_timeframe) in enumerate(zip(flow, flow[1:])):
                expected_count = timeframe_candle_count(parent_timeframe, child_timeframe)
                parent_duration = int(TIMEFRAME_SECONDS[parent_timeframe])
                child_archive = candle_archives.get(child_timeframe, [])
                child_open_times = open_times.get(child_timeframe, [])
                windows: List[Dict[str, Any]] = []
                next_parent_refs: List[Tuple[int, int]] = []

                for parent_candle_time, parent_candle_index in parent_refs:
                    parent_end_time = int(parent_candle_time) + parent_duration
                    child_start_index = bisect_left(child_open_times, int(parent_candle_time))
                    child_search_end = bisect_left(child_open_times, parent_end_time)
                    candidate_rows = child_archive[child_start_index:child_search_end]

                    selected_rows = select_child_candles(
                        int(parent_candle_time),
                        parent_timeframe,
                        candidate_rows,
                        child_timeframe,
                        as_of_time=decision_time,
                    )
                    selected_count = len(selected_rows)
                    child_end_index = child_start_index + selected_count
                    complete = selected_count == expected_count

                    windows.append(
                        {
                            "parent_candle_index": int(parent_candle_index),
                            "parent_candle_time": int(parent_candle_time),
                            "child_start_index": int(child_start_index),
                            "child_end_index": int(child_end_index),
                            "available_child_count": int(selected_count),
                            "expected_child_count": int(expected_count),
                            "complete": bool(complete),
                        }
                    )
                    total_windows += 1
                    if not complete:
                        incomplete_windows += 1

                    for offset, child_candle in enumerate(selected_rows):
                        next_parent_refs.append(
                            (int(child_candle.time), int(child_start_index + offset))
                        )

                if len(flow) == 2:
                    child_role = "ENTRY"
                elif level_index == 0:
                    child_role = "CONFIRMATION"
                else:
                    child_role = "PRECISE_ENTRY"

                level_records.append(
                    {
                        "level": int(level_index + 1),
                        "parent_timeframe": parent_timeframe,
                        "child_timeframe": child_timeframe,
                        "child_role": child_role,
                        "expected_child_count_per_parent": int(expected_count),
                        "windows": windows,
                    }
                )
                parent_refs = next_parent_refs

        if len(flow) == 1:
            status = "SINGLE_TIMEFRAME"
            complete_points += 1
        elif setup_index is None or decision_time is None:
            status = "NO_PARENT_CANDLE"
            points_without_parent += 1
        elif any(
            not window.get("complete", False)
            for level in level_records
            for window in level.get("windows", [])
        ):
            status = "PARTIAL"
            partial_points += 1
        else:
            status = "COMPLETE"
            complete_points += 1

        point["coarse_to_fine_windows"] = {
            "plan_id": timeframe_plan.configuration_id,
            "flow": list(flow),
            "setup_candle_time": setup_candle_time,
            "setup_candle_index": setup_index,
            "status": status,
            "levels": level_records,
        }

    return {
        "plan_id": timeframe_plan.configuration_id,
        "flow": list(flow),
        "decision_point_count": len(decision_timeline),
        "complete_point_count": complete_points,
        "partial_point_count": partial_points,
        "points_without_parent_candle": points_without_parent,
        "parent_child_window_count": total_windows,
        "incomplete_parent_child_window_count": incomplete_windows,
    }


def _build_manual_trade_targets(
    setups: Sequence[UserSetup],
    identity_payload: Mapping[str, str],
) -> List[Dict[str, Any]]:
    """Project manual Learning trades into target-only records for the new model."""
    targets: List[Dict[str, Any]] = []
    for setup in setups:
        direction = "BUY" if setup.direction == "LONG" else "SELL" if setup.direction == "SHORT" else None
        decision_time = setup.decision_time
        entry_time = setup.entry_candle_time
        valid_prices = all(
            value is not None and math.isfinite(float(value)) and float(value) > 0.0
            for value in (setup.entry, setup.sl, setup.tp)
        )
        geometry_valid = False
        if valid_prices and direction == "BUY":
            geometry_valid = float(setup.sl) < float(setup.entry) < float(setup.tp)
        elif valid_prices and direction == "SELL":
            geometry_valid = float(setup.tp) < float(setup.entry) < float(setup.sl)

        validation_errors = list(setup.validation_errors) + list(setup.label_validation_errors)
        if decision_time is None:
            validation_errors.append("Manual trade has no valid decision_time.")
        if entry_time is None:
            validation_errors.append("Manual trade has no valid entry_time.")
        if decision_time is not None and entry_time is not None and decision_time > entry_time:
            validation_errors.append("Manual trade decision_time is after entry_time.")
        if not valid_prices:
            validation_errors.append("Manual trade requires positive finite ENTRY, SL and TP prices.")
        elif not geometry_valid:
            validation_errors.append("Manual trade ENTRY, SL and TP do not match its direction.")

        targets.append(
            {
                "sample_id": f"MANUAL:{setup.id}",
                "setup_id": int(setup.id),
                **dict(identity_payload),
                "decision_time": int(decision_time) if decision_time is not None else None,
                "entry_time": int(entry_time) if entry_time is not None else None,
                "action_target": direction,
                "entry_target": float(setup.entry) if setup.entry is not None else None,
                "stop_loss_target": float(setup.sl) if setup.sl is not None else None,
                "take_profit_target": float(setup.tp) if setup.tp is not None else None,
                "end_time": int(setup.end_time) if setup.end_time is not None else None,
                "outcome_target": setup.actual_outcome,
                "outcome_status": setup.outcome_status,
                "target_source": "MANUAL_LEARNING_SETUP",
                "training_eligible": not validation_errors,
                "outcome_eligible": bool(setup.has_known_outcome),
                "validation_errors": sorted(set(validation_errors)),
            }
        )

    return targets


def _generate_no_trade_candidates(
    market: str,
    candles_by_timeframe: Mapping[str, Sequence[Candle]],
    setups: Sequence[UserSetup],
    decision_timeframe: Optional[str],
    *,
    sample_every: int,
    exclusion_seconds: int,
    identity_payload: Mapping[str, str],
    progress: Optional[_PhaseAProgress] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Build market-only candidate times without assigning WAIT labels prematurely."""
    if decision_timeframe is None:
        return [], ["No decision timeframe is available for no-trade sampling."]

    if isinstance(sample_every, bool) or int(sample_every) <= 0:
        raise ValueError("no_trade_sample_every must be a positive integer.")
    if isinstance(exclusion_seconds, bool) or int(exclusion_seconds) < 0:
        raise ValueError("no_trade_exclusion_seconds must be non-negative.")

    generator, issue = _load_optional_engine_function("dataset", "make_negative_times")
    if generator is None:
        return [], [issue or "No-trade candidate generation is unavailable."]

    try:
        raw_candidates = _invoke_with_supported_keywords(
            generator,
            candles_by_timeframe=candles_by_timeframe,
            market=market,
            setups=setups,
            timeframe=decision_timeframe,
            sample_every=int(sample_every),
            exclusion_seconds=int(exclusion_seconds),
        )
    except Exception as error:
        return [], [f"Could not generate no-trade candidates: {error}"]

    if not isinstance(raw_candidates, Sequence) or isinstance(raw_candidates, (str, bytes)):
        return [], ["The no-trade candidate generator returned an invalid value."]

    if progress is not None:
        progress.update(9.5, "A4/8 TRADE TARGETS", "Filtering no-trade decision candidates.")

    decision_candles = list(candles_by_timeframe.get(decision_timeframe, []))
    decision_duration = int(TIMEFRAME_SECONDS[decision_timeframe])
    latest_market_time = (
        int(decision_candles[-1].time) + decision_duration
        if decision_candles
        else None
    )
    positive_times = {
        int(value)
        for setup in setups
        for value in (setup.decision_time, setup.entry_candle_time)
        if value is not None
    }
    active_intervals: List[Tuple[int, int]] = []
    for setup in setups:
        entry_time = setup.entry_candle_time
        start_time = setup.decision_time if setup.decision_time is not None else entry_time
        if start_time is None:
            continue
        close_time = setup.end_time if setup.end_time is not None else latest_market_time
        if close_time is not None and int(close_time) >= int(start_time):
            active_intervals.append((int(start_time), int(close_time)))

    candidates: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for raw in raw_candidates:
        if not isinstance(raw, Mapping):
            continue
        decision_time = parse_timestamp(raw.get("decision_time"))
        if decision_time is None or decision_time in seen:
            continue
        if any(
            abs(decision_time - positive_time) <= int(exclusion_seconds)
            for positive_time in positive_times
        ):
            continue
        if latest_market_time is not None and decision_time > latest_market_time:
            continue
        if any(start <= decision_time <= stop for start, stop in active_intervals):
            continue
        seen.add(decision_time)
        record = copy.deepcopy(dict(raw))
        record.update(dict(identity_payload))
        record.update(
            {
                "sample_id": f"NO_TRADE:{market}:{decision_time}",
                "decision_time": int(decision_time),
                "sample_type": "NO_TRADE_CANDIDATE",
                "target": None,
                "action_target": None,
                "label_status": "UNLABELLED_REQUIRES_WAIT_POLICY",
                "training_eligible": False,
                "target_source": None,
            }
        )
        candidates.append(record)
        if progress is not None and (len(candidates) % 512 == 0):
            progress.update_fraction(
                9.5,
                10.8,
                len(candidates),
                max(1, len(raw_candidates)),
                "A4/8 TRADE TARGETS",
                f"Filtering no-trade candidates: {len(candidates)}/{len(raw_candidates)} accepted.",
            )

    candidates.sort(key=lambda item: int(item["decision_time"]))
    if progress is not None:
        progress.update(10.8, "A4/8 TRADE TARGETS", "No-trade candidate filtering completed.")
    return candidates, []


# ============================================================================
# OPTIONAL ENGINE MODULE INTEGRATION
# ============================================================================

def _engine_module_name(module_name: str) -> str:
    """Return the package-qualified name of an engine module."""
    package_name = __package__ or "engine"
    return f"{package_name}.{module_name}"


def _load_optional_engine_module(module_name: str) -> Tuple[Optional[Any], Optional[str]]:
    """Load an engine module while distinguishing absence from internal import errors."""
    qualified_name = _engine_module_name(module_name)
    try:
        return importlib.import_module(qualified_name), None
    except ModuleNotFoundError as error:
        missing_name = error.name or ""
        if missing_name in {qualified_name, module_name, qualified_name.rsplit(".", 1)[0]}:
            return None, f"{qualified_name} is not available."
        raise


def _load_optional_engine_function(
    module_name: str,
    function_name: str,
) -> Tuple[Optional[Any], Optional[str]]:
    """Load a callable from a future engine module without hiding dependency errors."""
    module, issue = _load_optional_engine_module(module_name)
    if module is None:
        return None, issue
    function = getattr(module, function_name, None)
    if not callable(function):
        return None, f"{module_name}.{function_name} is not implemented."
    return function, None


def _invoke_with_supported_keywords(function: Any, *args: Any, **kwargs: Any) -> Any:
    """Call a function with only keyword arguments accepted by its signature."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(*args, **kwargs)

    accepts_arbitrary_keywords = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_arbitrary_keywords:
        return function(*args, **kwargs)

    selected = {
        key: value
        for key, value in kwargs.items()
        if key in signature.parameters
    }
    return function(*args, **selected)


def _load_historical_data(
    market: str,
    timeframes: Sequence[str],
    identity: ClientIdentity,
    *,
    progress: Optional[_PhaseAProgress] = None,
) -> Tuple[Dict[str, List[Candle]], Dict[str, Dict[str, Any]], List[str]]:
    """Load shared market archives and return normalized candles plus reports."""
    if not timeframes:
        return {}, {}, []

    module, module_issue = _load_optional_engine_module("history")
    if module is None:
        return {}, {}, [module_issue or "Historical data module is unavailable."]

    loader = getattr(module, "load_candles_with_reports", None)
    loader_kind = "with_reports"
    if not callable(loader):
        loader = getattr(module, "load_candles_for_timeframes", None)
        loader_kind = "plain"

    if not callable(loader):
        return {}, {}, ["history does not expose a supported candle loader."]

    raw_candles: Any
    raw_reports: Any
    single_loader = getattr(module, "load_candles_with_report", None)

    # When progress reporting is active, read one timeframe at a time so the
    # overall preparation callback can advance between historical archives.
    if progress is not None and progress.callback is not None and callable(single_loader):
        raw_candles = {}
        raw_reports = {}
        for timeframe_index, timeframe in enumerate(timeframes):
            try:
                loaded_one = _invoke_with_supported_keywords(
                    single_loader,
                    market,
                    timeframe,
                    identity=identity,
                )
            except Exception as error:
                return {}, {}, [f"Could not load historical candles for {timeframe}: {error}"]

            if not isinstance(loaded_one, tuple) or len(loaded_one) != 2:
                return {}, {}, [
                    f"history.load_candles_with_report returned an invalid value for {timeframe}."
                ]
            raw_candles[timeframe], raw_reports[timeframe] = loaded_one
            progress.update_fraction(
                3.0,
                4.4,
                timeframe_index + 1,
                len(timeframes),
                "A2/8 HISTORICAL CANDLES",
                f"Loaded historical archive: {timeframe} ({timeframe_index + 1}/{len(timeframes)}).",
            )
    else:
        try:
            loaded = _invoke_with_supported_keywords(
                loader,
                market,
                list(timeframes),
                identity=identity,
            )
        except Exception as error:
            return {}, {}, [f"Could not load historical candles: {error}"]

        if loader_kind == "with_reports":
            if not isinstance(loaded, tuple) or len(loaded) != 2:
                return {}, {}, ["history.load_candles_with_reports returned an invalid value."]
            raw_candles, raw_reports = loaded
        else:
            raw_candles = loaded
            raw_reports = {}

    if not isinstance(raw_candles, Mapping):
        return {}, {}, ["The historical candle loader did not return a mapping."]
    if not isinstance(raw_reports, Mapping):
        raw_reports = {}

    normalized: Dict[str, List[Candle]] = {}
    reports: Dict[str, Dict[str, Any]] = {}
    issues: List[str] = []

    for timeframe_index, timeframe in enumerate(timeframes):
        raw_rows = raw_candles.get(timeframe, raw_candles.get(str(timeframe).lower(), []))
        candles, quality = normalize_candles(raw_rows or [])
        normalized[timeframe] = candles

        source_report = raw_reports.get(timeframe, {})
        report = dict(source_report) if isinstance(source_report, Mapping) else {}
        report.update(_candle_coverage(candles))
        report.update(quality)
        reports[timeframe] = report

        if quality["invalid_candle_count"]:
            issues.append(
                f"{timeframe} archive contains {quality['invalid_candle_count']} invalid candle row(s)."
            )
        if quality["duplicate_candle_count"]:
            issues.append(
                f"{timeframe} archive contains {quality['duplicate_candle_count']} duplicate timestamp(s)."
            )
        if progress is not None:
            progress.update_fraction(
                4.4 if progress.callback is not None else 3.0,
                5.0,
                timeframe_index + 1,
                len(timeframes),
                "A2/8 HISTORICAL CANDLES",
                f"Validating historical candles: {timeframe} ({timeframe_index + 1}/{len(timeframes)}).",
            )

    return normalized, reports, issues


def _build_automatic_levels(
    candles_by_timeframe: Dict[str, List[Candle]],
    setups: Sequence[UserSetup],
) -> Tuple[Dict[int, List[Dict[str, Any]]], List[str]]:
    """Build automatic Support and Resistance levels at each setup decision time."""
    builder, issue = _load_optional_engine_function(
        "features",
        "build_auto_levels_for_setups",
    )
    if builder is None:
        return {}, [issue or "Automatic level builder is unavailable."]

    try:
        result = builder(
            candles_by_timeframe=candles_by_timeframe,
            setups=setups,
        )
    except Exception as error:
        return {}, [f"Could not build automatic market levels: {error}"]

    if not isinstance(result, Mapping):
        return {}, ["features.build_auto_levels_for_setups returned an invalid value."]

    normalized: Dict[int, List[Dict[str, Any]]] = {}
    for setup in setups:
        levels = result.get(setup.id, result.get(str(setup.id), []))
        normalized[setup.id] = [
            copy.deepcopy(dict(level))
            for level in (levels or [])
            if isinstance(level, Mapping)
        ]
    return normalized, []


# ============================================================================
# MARKET MEMORY AND CUSTOMER RESULT ASSEMBLY
# ============================================================================

def _project_record(
    record: Mapping[str, Any],
    fields: Sequence[str],
) -> Dict[str, Any]:
    """Copy only explicitly approved fields from a historical record."""
    projected: Dict[str, Any] = {}
    for field_name in fields:
        if field_name in record:
            projected[field_name] = copy.deepcopy(record[field_name])
    return projected



def _load_market_memory(
    market: str,
    setups: Sequence[UserSetup],
    decision_times: Optional[Sequence[int]] = None,
    required_timeframes: Optional[Sequence[str]] = None,
    *,
    progress: Optional[_PhaseAProgress] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], Dict[str, Any], List[str]]:

    """Load market patterns and events known by the latest training decision."""
    if decision_times is None:
        resolved_decision_times = [
            int(setup.decision_time)
            for setup in setups
            if setup.decision_time is not None
        ]
    else:
        resolved_decision_times = []
        for value in decision_times:
            parsed = parse_timestamp(value)
            if parsed is not None:
                resolved_decision_times.append(parsed)
    if not resolved_decision_times:
        return {}, {}, {"pattern_count": 0, "event_count": 0, "skipped_without_recognition_time": 0}, []

    maximum_decision_time = max(resolved_decision_times)
    storage_module, module_issue = _load_optional_engine_module("storage")
    if storage_module is None:
        return {}, {}, {}, [module_issue or "Historical storage module is unavailable."]

    storage_class = getattr(storage_module, "HistoricalStorage", None)
    if callable(storage_class):
        storage = storage_class()
        pattern_iterator = getattr(storage, "iter_pattern_occurrences", None)
        event_iterator = getattr(storage, "iter_market_events", None)
    else:
        storage = storage_module
        pattern_iterator = getattr(storage, "iter_pattern_occurrences", None)
        event_iterator = getattr(storage, "iter_market_events", None)

    if not callable(pattern_iterator) or not callable(event_iterator):
        return {}, {}, {}, ["engine.storage does not expose market history iterators."]

    patterns_by_timeframe: Dict[str, List[Dict[str, Any]]] = {}
    events_by_timeframe: Dict[str, List[Dict[str, Any]]] = {}


    # Restrict market-memory reads to the timeframes used by the setups.
    selected_timeframes = (
        select_required_timeframes(required_timeframes)
        if required_timeframes is not None
        else list(SUPPORTED_TIMEFRAMES)
    )

    issues: List[str] = []
    skipped_without_recognition_time = 0
    skipped_invalid_pattern_chronology = 0

    for timeframe_index, timeframe in enumerate(selected_timeframes):
        try:
            raw_patterns = list(
                _invoke_with_supported_keywords(
                    pattern_iterator,
                    market,
                    timeframe=timeframe,
                    end_time=maximum_decision_time,
                )
            )
        except Exception as error:
            issues.append(f"Could not read {timeframe} pattern archive: {error}")
            raw_patterns = []

        normalized_patterns: List[Dict[str, Any]] = []
        for record in raw_patterns:
            if not isinstance(record, Mapping):
                continue
            recognized_at = parse_timestamp(record.get("recognized_at"))
            if recognized_at is None:
                skipped_without_recognition_time += 1
                continue
            occurrence_start = parse_timestamp(record.get("occurrence_start"))
            occurrence_end = parse_timestamp(record.get("occurrence_end"))
            if recognized_at > maximum_decision_time:
                continue
            if (
                occurrence_start is None
                or occurrence_end is None
                or occurrence_end < occurrence_start
                or recognized_at < occurrence_end
            ):
                skipped_invalid_pattern_chronology += 1
                continue
            projected = _project_record(record, _PATTERN_INPUT_FIELDS)
            projected["occurrence_start"] = occurrence_start
            projected["occurrence_end"] = occurrence_end
            projected["recognized_at"] = recognized_at
            projected["available_at"] = recognized_at
            normalized_patterns.append(projected)

        normalized_patterns.sort(
            key=lambda record: (
                int(record.get("recognized_at", 0)),
                int(record.get("occurrence_start", 0)),
                str(record.get("pattern_id", "")),
            )
        )
        patterns_by_timeframe[timeframe] = normalized_patterns

        try:
            raw_events = list(
                _invoke_with_supported_keywords(
                    event_iterator,
                    market,
                    timeframe=timeframe,
                    end_time=maximum_decision_time,
                )
            )
        except Exception as error:
            issues.append(f"Could not read {timeframe} market event archive: {error}")
            raw_events = []

        normalized_events: List[Dict[str, Any]] = []
        for record in raw_events:
            if not isinstance(record, Mapping):
                continue
            recognized_at = parse_timestamp(record.get("recognized_at"))
            if recognized_at is None:
                skipped_without_recognition_time += 1
                continue
            if recognized_at > maximum_decision_time:
                continue
            projected = _project_record(record, _MARKET_EVENT_INPUT_FIELDS)
            projected["recognized_at"] = recognized_at
            projected["available_at"] = recognized_at
            normalized_events.append(projected)

        normalized_events.sort(
            key=lambda record: (
                int(record.get("recognized_at", 0)),
                int(record.get("event_time", 0)),
                str(record.get("event_type", "")),
            )
        )
        events_by_timeframe[timeframe] = normalized_events
        if progress is not None:
            progress.update_fraction(
                14.0,
                14.8,
                timeframe_index + 1,
                len(selected_timeframes),
                "A6/8 MARKET MEMORY",
                f"Loading stored market patterns and events: {timeframe} ({timeframe_index + 1}/{len(selected_timeframes)}).",
            )

    report = {
        "pattern_count": sum(len(records) for records in patterns_by_timeframe.values()),
        "event_count": sum(len(records) for records in events_by_timeframe.values()),
        "pattern_counts_by_timeframe": {
            timeframe: len(records)
            for timeframe, records in patterns_by_timeframe.items()
        },
        "event_counts_by_timeframe": {
            timeframe: len(records)
            for timeframe, records in events_by_timeframe.items()
        },
        "skipped_without_recognition_time": skipped_without_recognition_time,
        "skipped_invalid_pattern_chronology": skipped_invalid_pattern_chronology,
        "maximum_decision_time": maximum_decision_time,
    }
    return patterns_by_timeframe, events_by_timeframe, report, issues


def _market_memory_by_setup(
    setups: Sequence[UserSetup],
    patterns_by_timeframe: Mapping[str, Sequence[Mapping[str, Any]]],
    events_by_timeframe: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    progress: Optional[_PhaseAProgress] = None,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Create an as-of snapshot of market patterns and events for every setup."""
    memory_by_setup: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for setup_index, setup in enumerate(setups):
        cutoff = setup.decision_time
        available_patterns: List[Dict[str, Any]] = []
        available_events: List[Dict[str, Any]] = []

        if cutoff is not None:
            for records in patterns_by_timeframe.values():
                available_patterns.extend(
                    copy.deepcopy(dict(record))
                    for record in records
                    if parse_timestamp(record.get("recognized_at")) is not None
                    and int(record["recognized_at"]) <= int(cutoff)
                )
            for records in events_by_timeframe.values():
                available_events.extend(
                    copy.deepcopy(dict(record))
                    for record in records
                    if parse_timestamp(record.get("recognized_at")) is not None
                    and int(record["recognized_at"]) <= int(cutoff)
                )

        available_patterns.sort(
            key=lambda record: (
                int(record.get("recognized_at", 0)),
                int(record.get("occurrence_start", 0)),
                str(record.get("pattern_id", "")),
            )
        )
        available_events.sort(
            key=lambda record: (
                int(record.get("recognized_at", 0)),
                int(record.get("event_time", 0)),
                str(record.get("event_type", "")),
            )
        )
        memory_by_setup[str(setup.id)] = {
            "patterns": available_patterns,
            "events": available_events,
        }
        if progress is not None:
            progress.update_fraction(
                14.8,
                15.0,
                setup_index + 1,
                len(setups),
                "A6/8 MARKET MEMORY",
                f"Building point-in-time market-memory snapshots: {setup_index + 1}/{len(setups)}.",
            )

    return memory_by_setup

# ============================================================================
# TRAINING DATA VALIDATION
# ============================================================================

def validate_training_data(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Validate bundle structure, identity scope and point-in-time separation."""
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(bundle, dict):
        return {
            "valid": False,
            "errors": ["Training data bundle must be a dictionary."],
            "warnings": [],
        }

    required_keys = {
        "identity",
        "market",
        "learning_setups",
        "setup_input_records",
        "setup_prediction_records",
        "setup_labels",
        "historical_data",
        "auto_levels_by_setup",
        "manual_levels_by_setup",
        "timeframe_data",
        "market_memory_by_setup",
        "setup_results",
        "report",
    }
    if int(bundle.get("schema_version", 0) or 0) >= 3:
        required_keys.update(
            {
                "decision_timeframe",
                "decision_timeline",
                "manual_trade_targets",
                "no_trade_candidates",
                "market_memory_archive",
            }
        )
    if int(bundle.get("schema_version", 0) or 0) >= 4:
        required_keys.add("timeframe_plan")
    missing_keys = sorted(required_keys - set(bundle))
    if missing_keys:
        errors.append("Missing bundle keys: " + ", ".join(missing_keys))

    identity = bundle.get("identity")
    if not isinstance(identity, Mapping):
        errors.append("Bundle identity must be a dictionary.")
    else:
        missing_identity = [
            field_name
            for field_name in ("user_id", "market", "strategy_id", "tradingbot_id")
            if not identity.get(field_name)
        ]
        if missing_identity:
            errors.append(
                "Bundle identity is incomplete: " + ", ".join(missing_identity)
            )
        if identity.get("market") != bundle.get("market"):
            errors.append("Bundle market does not match its customer identity.")

    identity_for_validation = identity if isinstance(identity, Mapping) else {}
    learning_setups = bundle.get("learning_setups", {})
    if not isinstance(learning_setups, Mapping):
        errors.append("learning_setups must be a dictionary.")
    else:
        normalized_setups = learning_setups.get("normalized", [])
        if not isinstance(normalized_setups, list):
            errors.append("learning_setups.normalized must be a list.")
        elif not normalized_setups:
            errors.append("The Learning setup file contains no setups.")

    report = bundle.get("report", {})
    if isinstance(report, Mapping):
        warnings.extend(str(item) for item in report.get("warnings", []))
        if report.get("missing_timeframes"):
            errors.append(
                "Missing historical archives for: "
                + ", ".join(report.get("missing_timeframes", []))
            )
        if report.get("invalid_setup_count", 0):
            errors.append(
                f"{report.get('invalid_setup_count')} Learning setup(s) contain invalid input fields."
            )
        if report.get("history_alignment_issues"):
            errors.extend(str(item) for item in report.get("history_alignment_issues", []))
        if report.get("pending_components"):
            errors.append(
                "Engine components are not ready: "
                + ", ".join(report.get("pending_components", []))
            )
        if not report.get("ready_for_next_stage", False) and not errors:
            errors.append("The Training Data Bundle is not complete yet.")
    else:
        errors.append("Bundle report must be a dictionary.")

    setup_inputs = bundle.get("setup_input_records", {})
    if isinstance(setup_inputs, Mapping):
        forbidden_fields = {
            "id",
            "predicted_at",
            "predicted_probability_at_entry",
            "actual_outcome",
            "end_time",
        }
        for id, input_record in setup_inputs.items():
            if not isinstance(input_record, Mapping):
                errors.append(f"Setup input record {id} is not a dictionary.")
                continue
            leaked = forbidden_fields.intersection(input_record)
            if leaked:
                errors.append(
                    f"Setup input record {id} contains outcome or prediction fields: "
                    + ", ".join(sorted(leaked))
                )

    historical_data = bundle.get("historical_data", {})
    timeframe_plan = bundle.get("timeframe_plan")
    plan_flow: List[str] = []
    schema_version = int(bundle.get("schema_version", 0) or 0)
    if schema_version >= 4 and not isinstance(timeframe_plan, Mapping):
        errors.append("Schema-v4 Training Data Bundle requires a valid timeframe_plan mapping.")
    elif timeframe_plan is not None:
        if not isinstance(timeframe_plan, Mapping):
            errors.append("timeframe_plan must be a mapping.")
        else:
            raw_flow = timeframe_plan.get("flow", timeframe_plan.get("timeframes", []))
            if not isinstance(raw_flow, list) or not 1 <= len(raw_flow) <= 3:
                errors.append("timeframe_plan.flow must contain one to three timeframe values.")
            else:
                normalized_flow = [str(value).strip().upper() for value in raw_flow]
                unsupported_flow = [
                    value for value in normalized_flow
                    if value not in TIMEFRAME_SECONDS
                ]
                if unsupported_flow:
                    errors.append(
                        "timeframe_plan.flow contains unsupported timeframe value(s): "
                        + ", ".join(unsupported_flow)
                    )
                else:
                    duplicate_flow = len(set(normalized_flow)) != len(normalized_flow)
                    sorted_flow = sorted(
                        normalized_flow,
                        key=lambda value: int(TIMEFRAME_SECONDS[value]),
                        reverse=True,
                    )
                    if duplicate_flow:
                        errors.append("timeframe_plan.flow contains duplicate timeframe values.")
                    if normalized_flow != sorted_flow:
                        errors.append("timeframe_plan.flow is not ordered from largest to smallest.")
                    if not duplicate_flow and normalized_flow == sorted_flow:
                        plan_flow = normalized_flow
                        expected_setup = plan_flow[0]
                        expected_entry = plan_flow[1] if len(plan_flow) > 1 else expected_setup
                        expected_precise = plan_flow[2] if len(plan_flow) == 3 else None
                        if str(timeframe_plan.get("setup_timeframe", "")).strip().upper() != expected_setup:
                            errors.append("timeframe_plan.setup_timeframe does not match its flow.")
                        if str(timeframe_plan.get("entry_timeframe", "")).strip().upper() != expected_entry:
                            errors.append("timeframe_plan.entry_timeframe does not match its flow.")
                        stored_precise = timeframe_plan.get("precise_timeframe")
                        stored_precise = (
                            str(stored_precise).strip().upper()
                            if stored_precise not in (None, "")
                            else None
                        )
                        if stored_precise != expected_precise:
                            errors.append("timeframe_plan.precise_timeframe does not match its flow.")
                        effective_entry = str(
                            timeframe_plan.get("effective_entry_timeframe", "")
                        ).strip().upper()
                        if effective_entry != (expected_precise or expected_entry):
                            errors.append("timeframe_plan.effective_entry_timeframe does not match its flow.")
                        if timeframe_plan.get("count") is not None and timeframe_plan.get("count") != len(plan_flow):
                            errors.append("timeframe_plan.count does not match its flow length.")
                        stored_timeframes = timeframe_plan.get("timeframes")
                        if stored_timeframes is not None and stored_timeframes != plan_flow:
                            errors.append("timeframe_plan.timeframes does not match its flow.")
            if not str(timeframe_plan.get("configuration_id", "")).strip():
                errors.append("timeframe_plan.configuration_id is missing.")

    point_in_time_data = (
        historical_data.get("point_in_time_candles_by_setup", {})
        if isinstance(historical_data, Mapping)
        else {}
    )
    timeframe_data = bundle.get("timeframe_data", [])
    if plan_flow and isinstance(historical_data, Mapping):
        if bundle.get("decision_timeframe") != plan_flow[0]:
            errors.append("Bundle decision_timeframe does not match the setup timeframe in timeframe_plan.")
        stored_timeframes = historical_data.get("timeframes", [])
        if isinstance(stored_timeframes, list) and set(str(value).upper() for value in stored_timeframes) != set(plan_flow):
            errors.append("Historical candle archives do not match timeframe_plan.flow.")

    if isinstance(point_in_time_data, Mapping) and isinstance(timeframe_data, list):
        cutoff_by_setup = {
            str(record.get("id")): record.get("decision_time")
            for record in timeframe_data
            if isinstance(record, Mapping)
        }
        for id, frames in point_in_time_data.items():
            cutoff = cutoff_by_setup.get(str(id))
            if cutoff is None or not isinstance(frames, Mapping):
                continue
            for timeframe, candles in frames.items():
                duration = TIMEFRAME_SECONDS.get(str(timeframe).upper())
                if duration is None:
                    errors.append(f"Unsupported timeframe in point-in-time data: {timeframe}.")
                    continue
                for candle in candles or []:
                    candle_time = parse_timestamp(_read_object_field(candle, "time"))
                    if candle_time is None or candle_time + duration > int(cutoff):
                        errors.append(
                            f"Setup {id} contains a candle not closed by its decision time."
                        )
                        break

    market_memory = bundle.get("market_memory_by_setup", {})
    if isinstance(market_memory, Mapping) and isinstance(timeframe_data, list):
        cutoff_by_setup = {
            str(record.get("id")): record.get("decision_time")
            for record in timeframe_data
            if isinstance(record, Mapping)
        }
        for id, memory in market_memory.items():
            cutoff = cutoff_by_setup.get(str(id))
            if cutoff is None or not isinstance(memory, Mapping):
                continue
            for collection_name in ("patterns", "events"):
                for record in memory.get(collection_name, []) or []:
                    recognized_at = parse_timestamp(record.get("recognized_at"))
                    if recognized_at is None or recognized_at > int(cutoff):
                        errors.append(
                            f"Setup {id} contains {collection_name} unavailable at its decision time."
                        )
                        break
                    if collection_name == "patterns":
                        occurrence_end = parse_timestamp(record.get("occurrence_end"))
                        if occurrence_end is None or occurrence_end > recognized_at:
                            errors.append(
                                f"Setup {id} contains a pattern recognized before its occurrence ended."
                            )
                            break

    setup_results = bundle.get("setup_results", [])

    if not isinstance(setup_results, list):
        errors.append("setup_results must be a list.")
        setup_results = []

    for result in setup_results:
        if not isinstance(result, Mapping):
            errors.append("A setup result is not a dictionary.")
            continue

        if result.get("actual_outcome") not in _VALID_OUTCOMES:
            errors.append("A setup result has an invalid actual_outcome.")
            continue

        entry_time = parse_timestamp(result.get("entry_time"))
        end_time = parse_timestamp(result.get("end_time"))

        if entry_time is None or end_time is None or end_time < entry_time:
            errors.append("A setup result has invalid entry_time or end_time.")

# ============================================================================
# TRAINING DATA BUNDLE ASSEMBLY
# ============================================================================

    setup_labels = bundle.get("setup_labels", [])

    if not isinstance(setup_labels, list):
        errors.append("setup_labels must be a list.")

    if int(bundle.get("schema_version", 0) or 0) >= 3:
        normalized_setups = (
            learning_setups.get("normalized", [])
            if isinstance(learning_setups, Mapping)
            else []
        )
        known_setup_ids = {
            int(setup.id)
            for setup in normalized_setups
            if getattr(setup, "id", None) is not None
        }

        decision_timeline = bundle.get("decision_timeline")
        if not isinstance(decision_timeline, list):
            errors.append("decision_timeline must be a list.")
            decision_timeline = []
        previous_decision_time: Optional[int] = None
        for index, point in enumerate(decision_timeline):
            if not isinstance(point, Mapping):
                errors.append(f"Decision timeline row {index} is not a mapping.")
                continue
            decision_time = parse_timestamp(point.get("decision_time"))
            cutoff_time = parse_timestamp(point.get("feature_cutoff_time"))
            if decision_time is None or cutoff_time != decision_time:
                errors.append(f"Decision timeline row {index} has an invalid feature cutoff.")
                continue
            if previous_decision_time is not None and decision_time <= previous_decision_time:
                errors.append("Decision timeline must be strictly chronological and unique.")
            previous_decision_time = decision_time
            timeframe = str(point.get("source_timeframe", "")).strip().upper()
            source_candle_time = parse_timestamp(point.get("source_candle_time"))
            if timeframe not in TIMEFRAME_SECONDS:
                errors.append(f"Decision timeline row {index} has an unsupported source timeframe.")
            elif source_candle_time is not None:
                if source_candle_time + int(TIMEFRAME_SECONDS[timeframe]) > decision_time:
                    errors.append(
                        f"Decision timeline row {index} uses a source candle not closed by its decision time."
                    )
            if plan_flow:
                if timeframe != plan_flow[0]:
                    errors.append(
                        f"Decision timeline row {index} does not use the setup timeframe as its source chart."
                    )
                nested_windows = point.get("coarse_to_fine_windows")
                if not isinstance(nested_windows, Mapping):
                    errors.append(f"Decision timeline row {index} has no coarse-to-fine window metadata.")
                else:
                    if nested_windows.get("plan_id") != timeframe_plan.get("configuration_id"):
                        errors.append(f"Decision timeline row {index} references a different timeframe plan.")
                    if nested_windows.get("flow") != plan_flow:
                        errors.append(f"Decision timeline row {index} has a different timeframe flow.")
                    if parse_timestamp(nested_windows.get("setup_candle_time")) != source_candle_time:
                        errors.append(f"Decision timeline row {index} has a mismatched setup candle timestamp.")
                    levels = nested_windows.get("levels", [])
                    if not isinstance(levels, list) or len(levels) != max(0, len(plan_flow) - 1):
                        errors.append(f"Decision timeline row {index} has an invalid coarse-to-fine level count.")
                    else:
                        candle_archives = historical_data.get("candles_by_timeframe", {}) if isinstance(historical_data, Mapping) else {}
                        if not isinstance(candle_archives, Mapping):
                            candle_archives = {}
                        for level_index, level in enumerate(levels):
                            if not isinstance(level, Mapping):
                                errors.append(f"Decision timeline row {index} level {level_index} is not a mapping.")
                                continue
                            parent_timeframe = plan_flow[level_index]
                            child_timeframe = plan_flow[level_index + 1]
                            if level.get("parent_timeframe") != parent_timeframe or level.get("child_timeframe") != child_timeframe:
                                errors.append(f"Decision timeline row {index} level {level_index} does not match timeframe flow.")
                                continue
                            expected_count = int(TIMEFRAME_SECONDS[parent_timeframe]) // int(TIMEFRAME_SECONDS[child_timeframe])
                            if level.get("expected_child_count_per_parent") != expected_count:
                                errors.append(f"Decision timeline row {index} level {level_index} has an invalid child candle ratio.")
                            expected_role = (
                                "ENTRY" if len(plan_flow) == 2
                                else "CONFIRMATION" if level_index == 0
                                else "PRECISE_ENTRY"
                            )
                            if level.get("child_role") != expected_role:
                                errors.append(f"Decision timeline row {index} level {level_index} has an invalid child role.")
                            windows = level.get("windows", [])
                            if not isinstance(windows, list):
                                errors.append(f"Decision timeline row {index} level {level_index} windows must be a list.")
                                continue
                            parent_rows = candle_archives.get(parent_timeframe, []) or []
                            child_rows = candle_archives.get(child_timeframe, []) or []
                            for window_index, window in enumerate(windows):
                                if not isinstance(window, Mapping):
                                    errors.append(f"Decision timeline row {index} has a malformed child window.")
                                    continue
                                try:
                                    parent_index = int(window.get("parent_candle_index"))
                                    child_start = int(window.get("child_start_index"))
                                    child_end = int(window.get("child_end_index"))
                                    available_count = int(window.get("available_child_count"))
                                except (TypeError, ValueError, OverflowError):
                                    errors.append(f"Decision timeline row {index} has invalid candle window indexes.")
                                    continue
                                if not (0 <= parent_index < len(parent_rows)):
                                    errors.append(f"Decision timeline row {index} has an out-of-range parent candle index.")
                                    continue
                                if not (0 <= child_start <= child_end <= len(child_rows)) or child_end - child_start != available_count:
                                    errors.append(f"Decision timeline row {index} has an invalid child candle index range.")
                                    continue
                                parent_time = parse_timestamp(_read_object_field(parent_rows[parent_index], "time"))
                                expected_parent_time = parse_timestamp(window.get("parent_candle_time"))
                                if parent_time is None or parent_time != expected_parent_time:
                                    errors.append(f"Decision timeline row {index} child window parent timestamp does not match its index.")
                                    continue
                                if available_count > expected_count:
                                    errors.append(f"Decision timeline row {index} has more child candles than the parent timeframe allows.")
                                    continue
                                if bool(window.get("complete")) != (available_count == expected_count):
                                    errors.append(f"Decision timeline row {index} has an inconsistent child-window completeness flag.")
                                if available_count:
                                    first_child_time = parse_timestamp(_read_object_field(child_rows[child_start], "time"))
                                    last_child_time = parse_timestamp(_read_object_field(child_rows[child_end - 1], "time"))
                                    parent_end = parent_time + int(TIMEFRAME_SECONDS[parent_timeframe])
                                    if (
                                        first_child_time is None
                                        or last_child_time is None
                                        or first_child_time < parent_time
                                        or last_child_time + int(TIMEFRAME_SECONDS[child_timeframe]) > parent_end
                                        or last_child_time + int(TIMEFRAME_SECONDS[child_timeframe]) > decision_time
                                    ):
                                        errors.append(f"Decision timeline row {index} contains child candles outside the closed parent window.")

            for forbidden in (
                "entry", "sl", "tp", "entry_target", "stop_loss_target",
                "take_profit_target", "actual_outcome", "outcome_target",
                "end_time", "label", "target",
            ):
                if forbidden in point:
                    errors.append(
                        f"Decision timeline row {index} contains target-only field '{forbidden}'."
                    )
            setup_ids = point.get("manual_setup_ids", [])
            if not isinstance(setup_ids, list):
                errors.append(f"Decision timeline row {index} manual_setup_ids must be a list.")
            else:
                for setup_id in setup_ids:
                    try:
                        parsed_id = int(setup_id)
                    except (TypeError, ValueError, OverflowError):
                        errors.append(f"Decision timeline row {index} has an invalid manual setup id.")
                        continue
                    if parsed_id not in known_setup_ids:
                        errors.append(
                            f"Decision timeline row {index} references unknown setup {parsed_id}."
                        )

        timeline_time_by_setup = {
            int(setup_id): int(point["decision_time"])
            for point in decision_timeline
            if isinstance(point, Mapping)
            for setup_id in point.get("manual_setup_ids", [])
            if str(setup_id).strip().isdigit()
        }

        manual_targets = bundle.get("manual_trade_targets")
        if not isinstance(manual_targets, list):
            errors.append("manual_trade_targets must be a list.")
            manual_targets = []
        seen_target_ids: set[int] = set()
        for index, target in enumerate(manual_targets):
            if not isinstance(target, Mapping):
                errors.append(f"Manual trade target row {index} is not a mapping.")
                continue
            setup_id = target.get("setup_id")
            try:
                parsed_setup_id = int(setup_id)
            except (TypeError, ValueError, OverflowError):
                errors.append(f"Manual trade target row {index} has an invalid setup_id.")
                continue
            if parsed_setup_id in seen_target_ids:
                errors.append(f"Manual trade target setup_id {parsed_setup_id} is duplicated.")
            seen_target_ids.add(parsed_setup_id)
            if parsed_setup_id not in known_setup_ids:
                errors.append(f"Manual trade target references unknown setup {parsed_setup_id}.")
            decision_time = parse_timestamp(target.get("decision_time"))
            entry_time = parse_timestamp(target.get("entry_time"))
            if decision_time is None or entry_time is None or decision_time > entry_time:
                errors.append(f"Manual trade target {parsed_setup_id} has invalid decision/entry chronology.")
            if target.get("action_target") not in {"BUY", "SELL"}:
                errors.append(f"Manual trade target {parsed_setup_id} has an invalid action_target.")
            if target.get("training_eligible"):
                if timeline_time_by_setup.get(parsed_setup_id) != decision_time:
                    errors.append(
                        f"Manual trade target {parsed_setup_id} is not aligned with its decision timeline point."
                    )
                prices = [
                    to_float(target.get("entry_target")),
                    to_float(target.get("stop_loss_target")),
                    to_float(target.get("take_profit_target")),
                ]
                if any(value is None or value <= 0.0 for value in prices):
                    errors.append(f"Manual trade target {parsed_setup_id} has invalid prices.")
                elif target.get("action_target") == "BUY" and not prices[1] < prices[0] < prices[2]:
                    errors.append(f"Manual BUY target {parsed_setup_id} has inconsistent ENTRY/SL/TP levels.")
                elif target.get("action_target") == "SELL" and not prices[2] < prices[0] < prices[1]:
                    errors.append(f"Manual SELL target {parsed_setup_id} has inconsistent ENTRY/SL/TP levels.")
            identity_fields = ("user_id", "market", "strategy_id", "tradingbot_id")
            for field_name in identity_fields:
                if target.get(field_name) != identity_for_validation.get(field_name):
                    errors.append(
                        f"Manual trade target {parsed_setup_id} has a mismatched {field_name}."
                    )

        no_trade_candidates = bundle.get("no_trade_candidates")
        if not isinstance(no_trade_candidates, list):
            errors.append("no_trade_candidates must be a list.")
            no_trade_candidates = []
        previous_no_trade_time: Optional[int] = None
        for index, candidate in enumerate(no_trade_candidates):
            if not isinstance(candidate, Mapping):
                errors.append(f"No-trade candidate row {index} is not a mapping.")
                continue
            decision_time = parse_timestamp(candidate.get("decision_time"))
            if decision_time is None:
                errors.append(f"No-trade candidate row {index} has an invalid decision_time.")
                continue
            if not any(
                parse_timestamp(point.get("decision_time")) == decision_time
                for point in decision_timeline
                if isinstance(point, Mapping)
            ):
                errors.append(
                    f"No-trade candidate row {index} is not represented in decision_timeline."
                )
            if previous_no_trade_time is not None and decision_time <= previous_no_trade_time:
                errors.append("No-trade candidates must be strictly chronological and unique.")
            previous_no_trade_time = decision_time
            if candidate.get("target") is not None or candidate.get("action_target") is not None:
                errors.append(f"No-trade candidate row {index} must remain unlabelled until labels.py assigns WAIT.")
            if candidate.get("training_eligible") is not False:
                errors.append(f"No-trade candidate row {index} cannot be training-eligible before target assignment.")
            identity_fields = ("user_id", "market", "strategy_id", "tradingbot_id")
            for field_name in identity_fields:
                if candidate.get(field_name) != identity_for_validation.get(field_name):
                    errors.append(f"No-trade candidate row {index} has a mismatched {field_name}.")

        archive = bundle.get("market_memory_archive")
        if not isinstance(archive, Mapping):
            errors.append("market_memory_archive must be a mapping.")
        else:
            maximum_timeline_time = max(
                (parse_timestamp(point.get("decision_time")) or 0 for point in decision_timeline if isinstance(point, Mapping)),
                default=0,
            )
            for archive_name, time_field in (
                ("patterns_by_timeframe", "recognized_at"),
                ("events_by_timeframe", "recognized_at"),
            ):
                archive_map = archive.get(archive_name, {})
                if not isinstance(archive_map, Mapping):
                    errors.append(f"market_memory_archive.{archive_name} must be a mapping.")
                    continue
                for timeframe, records in archive_map.items():
                    if not isinstance(records, list):
                        errors.append(f"Market memory archive {archive_name}.{timeframe} must be a list.")
                        continue
                    previous_recognition: Optional[int] = None
                    for record in records:
                        if not isinstance(record, Mapping):
                            errors.append(f"Market memory archive {archive_name}.{timeframe} contains an invalid row.")
                            continue
                        recognized_at = parse_timestamp(record.get(time_field))
                        if recognized_at is None or recognized_at > maximum_timeline_time:
                            errors.append(f"Market memory archive {archive_name}.{timeframe} contains data unavailable by the final decision time.")
                            continue
                        if previous_recognition is not None and recognized_at < previous_recognition:
                            errors.append(f"Market memory archive {archive_name}.{timeframe} is not chronological.")
                        previous_recognition = recognized_at

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
    }

def _prepare_training_data_impl(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
    point_in_time_candle_limit: int = DEFAULT_POINT_IN_TIME_CANDLE_LIMIT,
    decision_timeframe: Optional[str] = None,
    no_trade_sample_every: int = DEFAULT_NO_TRADE_SAMPLE_EVERY,
    no_trade_exclusion_seconds: int = DEFAULT_NO_TRADE_EXCLUSION_SECONDS,
    _progress: Optional[_PhaseAProgress] = None,
) -> Dict[str, Any]:
    """Assemble full-market history and point-in-time autonomous decision samples.

    Manual Learning trades are projected into a separate target collection.
    Candle decision points and no-trade candidates contain input metadata only;
    their WAIT/BUY/SELL targets are assigned later by engine.labels.
    """
    if isinstance(point_in_time_candle_limit, bool):
        raise ValueError("point_in_time_candle_limit must be a positive integer.")
    candle_limit = int(point_in_time_candle_limit)
    if candle_limit <= 0:
        raise ValueError("point_in_time_candle_limit must be greater than zero.")
    if isinstance(no_trade_sample_every, bool) or int(no_trade_sample_every) <= 0:
        raise ValueError("no_trade_sample_every must be a positive integer.")
    if isinstance(no_trade_exclusion_seconds, bool) or int(no_trade_exclusion_seconds) < 0:
        raise ValueError("no_trade_exclusion_seconds must be non-negative.")

    resolved = _resolve_ai_identity(
        market,
        identity=identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    normalized_market = safe_market_folder(resolved.market)
    identity_payload = _identity_to_dict(resolved)

    if _progress is not None:
        _progress.update(1, "A1/8 LEARNING DATA", "Loading the user's Learning trade records.")
    raw_records = load_learning_setup_records(
        normalized_market,
        identity=resolved,
    )
    try:
        timeframe_plan = build_timeframe_plan_from_setups(raw_records)
    except TimeframeError as error:
        raise DataBundleError(f"Learning timeframe configuration is invalid: {error}") from error

    setups = normalize_learning_setups(raw_records)
    if _progress is not None:
        _progress.update(
            2,
            "A1/8 LEARNING DATA",
            f"Loaded and normalized {len(setups)} Learning trade(s).",
        )

    required_timeframes = list(timeframe_plan.flow)

    # The largest configured timeframe is the main setup and scanning chart.
    if decision_timeframe is not None:
        requested_decision_timeframe = str(decision_timeframe).strip().upper()
        if requested_decision_timeframe not in TIMEFRAME_SECONDS:
            raise ValueError(
                f"Unsupported decision timeframe '{requested_decision_timeframe}' for the current runtime."
            )
        if requested_decision_timeframe != timeframe_plan.setup_timeframe:
            raise DataBundleError(
                "decision_timeframe must match the largest setup timeframe "
                f"defined by the Timeframe Manager ({timeframe_plan.setup_timeframe})."
            )

    load_timeframes = list(timeframe_plan.flow)

    if _progress is not None:
        _progress.update(
            3,
            "A2/8 HISTORICAL CANDLES",
            f"Loading historical candles for {len(load_timeframes)} timeframe(s).",
        )
    candles_by_timeframe, history_reports, history_issues = _load_historical_data(
        normalized_market,
        load_timeframes,
        resolved,
        progress=_progress,
    )
    if _progress is not None and _progress.last_progress < 5:
        _progress.update(
            5,
            "A2/8 HISTORICAL CANDLES",
            "Historical candle loading and normalization completed.",
        )
        loaded_candle_count = sum(
            len(candles_by_timeframe.get(timeframe, []))
            for timeframe in load_timeframes
        )
        print(
            f"[PHASE A] Inputs loaded | trades={len(setups)} | "
            f"timeframes={len(load_timeframes)} | candles={loaded_candle_count}",
            flush=True,
        )

    selected_decision_timeframe = _select_decision_timeframe(
        candles_by_timeframe,
        timeframe_plan.setup_timeframe,
    )
    if _progress is not None:
        _progress.update(6, "A3/8 DECISION TIMELINE", "Building the chronological decision timeline.")
    decision_timeline = _build_decision_timeline(
        candles_by_timeframe,
        setups,
        selected_decision_timeframe,
        progress=_progress,
    )
    coarse_to_fine_report = _build_coarse_to_fine_windows(
        timeframe_plan,
        candles_by_timeframe,
        decision_timeline,
    )
    if _progress is not None and _progress.last_progress < 8:
        _progress.update(8, "A3/8 DECISION TIMELINE", "Decision timeline completed.")
    if _progress is not None:
        _progress.update(9, "A4/8 TRADE TARGETS", "Preparing manual trade targets and NO TRADE candidates.")
    manual_trade_targets = _build_manual_trade_targets(
        setups,
        identity_payload,
    )
    timeline_setup_ids = {
        int(setup_id)
        for point in decision_timeline
        for setup_id in point.get("manual_setup_ids", [])
    }
    for target in manual_trade_targets:
        if int(target["setup_id"]) not in timeline_setup_ids:
            target["training_eligible"] = False
            target["validation_errors"] = sorted(
                set(target.get("validation_errors", []))
                | {"Manual trade has no usable historical decision point."}
            )
    no_trade_candidates, no_trade_issues = _generate_no_trade_candidates(
        normalized_market,
        candles_by_timeframe,
        setups,
        selected_decision_timeframe,
        sample_every=int(no_trade_sample_every),
        exclusion_seconds=int(no_trade_exclusion_seconds),
        identity_payload=identity_payload,
        progress=_progress,
    )

    no_trade_times = {
        int(candidate["decision_time"])
        for candidate in no_trade_candidates
        if candidate.get("decision_time") is not None
    }
    for point in decision_timeline:
        point["no_trade_sample_candidate"] = int(point["decision_time"]) in no_trade_times
        if point["manual_setup_ids"]:
            point["sample_type"] = "MANUAL_TRADE"
        elif point["no_trade_sample_candidate"]:
            point["sample_type"] = "NO_TRADE_CANDIDATE"
        else:
            point["sample_type"] = "MARKET_CONTEXT"

    if _progress is not None:
        _progress.update(11, "A4/8 TRADE TARGETS", "Manual targets and NO TRADE candidates completed.")
        _progress.update(12, "A5/8 SUPPORT RESISTANCE", "Building automatic and manual Support/Resistance levels.")

    auto_levels_by_setup, feature_issues = _build_automatic_levels(
        candles_by_timeframe,
        setups,
    )
    manual_levels_by_setup = extract_manual_levels(setups)
    if _progress is not None:
        _progress.update(13, "A5/8 SUPPORT RESISTANCE", "Support/Resistance preparation completed.")

    candle_counts = {
        timeframe: len(candles_by_timeframe.get(timeframe, []))
        for timeframe in load_timeframes
    }
    timeline_times = [int(point["decision_time"]) for point in decision_timeline]
    if _progress is not None:
        _progress.update(14, "A6/8 MARKET MEMORY", "Loading stored patterns and market events.")

    patterns_by_timeframe, events_by_timeframe, market_memory_report, market_memory_issues = (
        _load_market_memory(
            normalized_market,
            setups,
            decision_times=timeline_times,
            required_timeframes=required_timeframes,
            progress=_progress,
        )
    )

    market_memory_by_setup = _market_memory_by_setup(
        setups,
        patterns_by_timeframe,
        events_by_timeframe,
        progress=_progress,
    )
    if _progress is not None and _progress.last_progress < 15:
        _progress.update(15, "A6/8 MARKET MEMORY", "Market-memory snapshots completed.")
    market_memory_archive = {
        "patterns_by_timeframe": patterns_by_timeframe,
        "events_by_timeframe": events_by_timeframe,
    }
    if _progress is not None:
        print(
            "[PHASE A] Context prepared | "
            f"decisions={len(decision_timeline)} | "
            f"manual_targets={len(manual_trade_targets)} | "
            f"no_trade_candidates={len(no_trade_candidates)} | "
            f"levels={sum(len(levels) for levels in auto_levels_by_setup.values())} | "
            f"patterns={int((market_memory_report or {}).get('pattern_count', 0) or 0)} | "
            f"events={int((market_memory_report or {}).get('event_count', 0) or 0)}",
            flush=True,
        )

    missing_timeframes = [
        timeframe
        for timeframe in required_timeframes
        if not candles_by_timeframe.get(timeframe)
    ]
    optional_missing_timeframes = [
        timeframe
        for timeframe in load_timeframes
        if timeframe not in required_timeframes and not candles_by_timeframe.get(timeframe)
    ]
    coverage_by_timeframe = {
        timeframe: _candle_coverage(candles_by_timeframe.get(timeframe, []))
        for timeframe in load_timeframes
    }
   
    # Precompute candle close-time indexes only once per timeframe.
    # These indexes are reused for every Learning setup.
    close_times_by_timeframe = {
        timeframe: [
            int(candle.time) + int(TIMEFRAME_SECONDS[timeframe])
            for candle in candles_by_timeframe.get(timeframe, [])
        ]
        for timeframe in SUPPORTED_TIMEFRAMES
    }

    timeframe_data: List[Dict[str, Any]] = []
    # Full archives are stored once. The dataset builder slices them per decision_time.
    # This avoids copying thousands of candles for every manual setup.
    point_in_time_candles_by_setup: Dict[str, Dict[str, List[Candle]]] = {}
    history_alignment_issues: List[str] = []

    if _progress is not None:
        _progress.update(16, "A7/8 POINT-IN-TIME HISTORY", "Building point-in-time history for each Learning trade.")

    for setup_index, setup in enumerate(setups):
        setup_required_timeframes = [
            timeframe
            for timeframe in (
                setup.setup_timeframe,
                setup.entry_timeframe,
                setup.resolution_timeframe,
            )
            if timeframe and timeframe in SUPPORTED_TIMEFRAMES
        ]
        decision_time = setup.decision_time
        available_at_decision: Dict[str, Dict[str, Any]] = {}
   
        for timeframe in SUPPORTED_TIMEFRAMES:
            full_history = candles_by_timeframe.get(timeframe, [])
            duration = int(TIMEFRAME_SECONDS[timeframe])

            # Reuse the precomputed index instead of rebuilding it per setup.
            close_times = close_times_by_timeframe[timeframe]

            closed_count = (
                bisect_right(close_times, int(decision_time))
                if decision_time is not None
                else 0
            )
            latest_closed = full_history[closed_count - 1] if closed_count > 0 else None
            available_at_decision[timeframe] = {
                "closed_candle_count": int(closed_count),
                "feature_candle_count": min(int(closed_count), candle_limit),
                "latest_closed_candle_time": (
                    int(latest_closed.time) if latest_closed is not None else None
                ),
                "latest_closed_candle_close_time": (
                    int(latest_closed.time) + duration if latest_closed is not None else None
                ),
                "available": latest_closed is not None,
            }

            if (
                timeframe in setup_required_timeframes
                and decision_time is not None
                and full_history
                and closed_count == 0
            ):
                history_alignment_issues.append(
                    f"Setup {setup.id} has no fully closed {timeframe} "
                    "candle available at its decision time."
                )

        timeframe_data.append(
            {
                "id": setup.id,
                "entry_time": setup.entry_candle_time,
                "decision_time": decision_time,
                "setup_timeframe": setup.setup_timeframe,
                "entry_timeframe": setup.entry_timeframe,
                "resolution_timeframe": setup.resolution_timeframe,
                "required_timeframes": setup_required_timeframes,
                "timeframe_plan_id": timeframe_plan.configuration_id,
                "timeframe_flow": list(timeframe_plan.flow),
                "effective_entry_timeframe": timeframe_plan.effective_entry_timeframe,
                "feature_timeframes": list(SUPPORTED_TIMEFRAMES),
                "available_at_decision": available_at_decision,
                "feature_candle_limit": candle_limit,
            }
        )
        if _progress is not None:
            _progress.update_fraction(
                16,
                18,
                setup_index + 1,
                len(setups),
                "A7/8 POINT-IN-TIME HISTORY",
                f"Aligning closed-candle history: {setup_index + 1}/{len(setups)} trades.",
            )

    setup_input_records = {
        str(setup.id): setup_input_record(setup)
        for setup in setups
    }
    setup_prediction_records = [
        prediction
        for setup in setups
        for prediction in [setup_prediction_record(setup)]
        if prediction is not None
    ]
    setup_results = [
        result
        for setup in setups
        for result in [setup_result_record(setup, normalized_market)]
        if result is not None
    ]

    # Keep the legacy binary label records during the engine migration.
    # engine.labels will replace their use with the autonomous multi-output targets.
    setup_labels = [
        {
            "id": result["id"],
            **identity_payload,
            "entry_time": result["entry_time"],
            "end_time": result["end_time"],
            "actual_outcome": result["actual_outcome"],
            "label": 1 if result["actual_outcome"] == "TP" else 0,
            "outcome_name": result["actual_outcome"],
            "label_target": "TP_BEFORE_SL",
            "label_source": "SETUPS_JSON",
        }
        for result in setup_results
    ]

    if _progress is not None:
        _progress.update(18, "A7/8 POINT-IN-TIME HISTORY", "Point-in-time history and records completed.")

    invalid_setup_count = sum(1 for setup in setups if setup.validation_errors)
    label_validation_error_count = sum(
        len(setup.label_validation_errors)
        for setup in setups
    )
    open_trade_count = sum(1 for setup in setups if setup.is_open)
    closed_trade_count = sum(1 for setup in setups if setup.is_closed)
    labelled_setup_count = len(setup_labels)
    manual_support_count = sum(
        1 for setup in setups for zone in setup.zones if zone.zone_type == "SUPPORT"
    )
    manual_resistance_count = sum(
        1 for setup in setups for zone in setup.zones if zone.zone_type == "RESISTANCE"
    )
    manual_zone_error_count = sum(
        len(zone.validation_errors)
        for setup in setups
        for zone in setup.zones
    )
    automatic_level_count = sum(
        len(levels)
        for levels in auto_levels_by_setup.values()
    )
    prediction_count = len(setup_prediction_records)
    eligible_manual_target_count = sum(
        1 for target in manual_trade_targets if target.get("training_eligible")
    )

    pending_components: List[str] = []
    if history_issues:
        pending_components.append("engine.history")
    if feature_issues:
        pending_components.append("engine.features")
    if market_memory_issues:
        pending_components.append("engine.storage")
    if no_trade_issues:
        pending_components.append("engine.dataset.no_trade_sampling")

    warnings = history_issues + feature_issues + market_memory_issues + no_trade_issues
    if optional_missing_timeframes:
        warnings.append(
            "Optional feature history is missing for: "
            + ", ".join(optional_missing_timeframes)
            + ". Missing timeframe feature blocks will be zero-filled."
        )
    if market_memory_report and not market_memory_report.get("pattern_count"):
        warnings.append("No recognized market pattern occurrences are available in storage.")
    if market_memory_report and not market_memory_report.get("event_count"):
        warnings.append("No recognized market events are available in storage.")
    if label_validation_error_count:
        warnings.append(
            f"{label_validation_error_count} trade-label issue(s) were excluded from legacy binary labels."
        )
    ineligible_target_count = len(manual_trade_targets) - eligible_manual_target_count
    if ineligible_target_count:
        warnings.append(
            f"{ineligible_target_count} manual trade target(s) require correction before autonomous training."
        )

    ready_for_next_stage = (
        bool(setups)
        and bool(decision_timeline)
        and eligible_manual_target_count > 0
        and invalid_setup_count == 0
        and not missing_timeframes
        and not history_alignment_issues
        and not pending_components
        and all(setup.id in auto_levels_by_setup for setup in setups)
        and all(setup.id in manual_levels_by_setup for setup in setups)
    )

    report = {
        "setup_count": len(setups),
        "valid_setup_count": len(setups) - invalid_setup_count,
        "invalid_setup_count": invalid_setup_count,
        "required_timeframes": list(required_timeframes),
        "timeframe_plan": timeframe_plan.as_dict(),
        "coarse_to_fine_windows": coarse_to_fine_report,
        "loaded_timeframes": [
            timeframe for timeframe in load_timeframes if candles_by_timeframe.get(timeframe)
        ],
        "feature_timeframes": list(SUPPORTED_TIMEFRAMES),
        "decision_timeframe": selected_decision_timeframe,
        "decision_timeline_schema_version": DECISION_TIMELINE_SCHEMA_VERSION,
        "decision_point_count": len(decision_timeline),
        "manual_trade_target_count": len(manual_trade_targets),
        "eligible_manual_trade_target_count": eligible_manual_target_count,
        "no_trade_candidate_count": len(no_trade_candidates),
        "no_trade_sample_every": int(no_trade_sample_every),
        "no_trade_exclusion_seconds": int(no_trade_exclusion_seconds),
        "candle_counts": candle_counts,
        "coverage_by_timeframe": coverage_by_timeframe,
        "history_load_reports": history_reports,
        "missing_timeframes": missing_timeframes,
        "optional_missing_timeframes": optional_missing_timeframes,
        "history_alignment_issues": history_alignment_issues,
        "point_in_time_candle_limit": candle_limit,
        "manual_zone_count": manual_support_count + manual_resistance_count,
        "manual_support_count": manual_support_count,
        "manual_resistance_count": manual_resistance_count,
        "manual_zone_validation_errors": manual_zone_error_count,
        "automatic_level_count": automatic_level_count,
        "automatic_level_counts_by_setup": {
            str(setup_id): len(levels)
            for setup_id, levels in auto_levels_by_setup.items()
        },
        "prediction_record_count": prediction_count,
        "setup_label_count": labelled_setup_count,
        "open_trade_count": open_trade_count,
        "closed_trade_count": closed_trade_count,
        "label_validation_error_count": label_validation_error_count,
        "setup_result_count": len(setup_results),
        "market_memory": market_memory_report,
        "market_pattern_counts_by_setup": {
            setup_id: len(records.get("patterns", []))
            for setup_id, records in market_memory_by_setup.items()
        },
        "market_event_counts_by_setup": {
            setup_id: len(records.get("events", []))
            for setup_id, records in market_memory_by_setup.items()
        },
        "pending_components": pending_components,
        "warnings": warnings,
        "issues": warnings + history_alignment_issues,
        "ready_for_next_stage": ready_for_next_stage,
    }

    bundle: Dict[str, Any] = {
        "schema_version": DATA_BUNDLE_SCHEMA_VERSION,
        "decision_timeline_schema_version": DECISION_TIMELINE_SCHEMA_VERSION,
        "status": "READY_FOR_NEXT_STAGE" if ready_for_next_stage else "INCOMPLETE",
        "identity": identity_payload,
        "market": normalized_market,
        "timeframe_plan": timeframe_plan.as_dict(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "learning_setups": {
            "raw": copy.deepcopy(raw_records),
            "normalized": setups,
        },
        "setup_input_records": setup_input_records,
        "setup_prediction_records": setup_prediction_records,
        "setup_labels": setup_labels,
        "manual_trade_targets": manual_trade_targets,
        "decision_timeframe": selected_decision_timeframe,
        "decision_timeline": decision_timeline,
        "no_trade_candidates": no_trade_candidates,
        "setup_results": setup_results,
        "historical_data": {
            "timeframes": list(load_timeframes),
            "candles_by_timeframe": candles_by_timeframe,
            "point_in_time_candles_by_setup": point_in_time_candles_by_setup,
        },
        "auto_levels_by_setup": auto_levels_by_setup,
        "manual_levels_by_setup": manual_levels_by_setup,
        "timeframe_data": timeframe_data,
        "market_memory_by_setup": market_memory_by_setup,
        "market_memory_archive": market_memory_archive,
        "report": report,
        "model_training_started": False,
    }

    if _progress is not None:
        _progress.update(19, "A8/8 BUNDLE VALIDATION", "Validating the completed Training Data Bundle.")
    bundle["validation"] = validate_training_data(bundle)
    if not bundle["validation"].get("valid"):
        bundle["status"] = "INVALID"
    if _progress is not None:
        _progress.update(20, "A8/8 BUNDLE VALIDATION", "Training Data Bundle validation completed.")
    return bundle


def prepare_training_data(
    market: str,
    user_id: Optional[str] = None,
    *,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
    identity: Optional[ClientIdentity] = None,
    point_in_time_candle_limit: int = DEFAULT_POINT_IN_TIME_CANDLE_LIMIT,
    decision_timeframe: Optional[str] = None,
    no_trade_sample_every: int = DEFAULT_NO_TRADE_SAMPLE_EVERY,
    no_trade_exclusion_seconds: int = DEFAULT_NO_TRADE_EXCLUSION_SECONDS,
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
) -> Dict[str, Any]:
    """Prepare Phase A data and report concise CMD logs plus optional progress updates."""
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable.")

    progress = _PhaseAProgress(progress_callback)
    normalized_market = str(market or "").strip().upper()
    print(
        f"[PHASE A] Started | market={normalized_market or 'UNKNOWN'}",
        flush=True,
    )
    progress.update(0, "A0/8 START", "Preparing Learning data and historical market context.")

    try:
        bundle = _prepare_training_data_impl(
            market,
            user_id,
            strategy_id=strategy_id,
            tradingbot_id=tradingbot_id,
            identity=identity,
            point_in_time_candle_limit=point_in_time_candle_limit,
            decision_timeframe=decision_timeframe,
            no_trade_sample_every=no_trade_sample_every,
            no_trade_exclusion_seconds=no_trade_exclusion_seconds,
            _progress=progress,
        )
    except Exception as error:
        print(
            f"[PHASE A][ERROR] Failed during {progress.current_stage}: "
            f"{type(error).__name__}: {error}",
            flush=True,
        )
        raise

    report = bundle.get("report", {}) if isinstance(bundle, Mapping) else {}
    report = report if isinstance(report, Mapping) else {}
    historical = bundle.get("historical_data", {}) if isinstance(bundle, Mapping) else {}
    historical = historical if isinstance(historical, Mapping) else {}
    candle_map = historical.get("candles_by_timeframe", {})
    candle_total = (
        sum(len(rows or []) for rows in candle_map.values())
        if isinstance(candle_map, Mapping)
        else 0
    )
    validation = bundle.get("validation", {}) if isinstance(bundle, Mapping) else {}
    validation = validation if isinstance(validation, Mapping) else {}
    elapsed = progress.elapsed_seconds
    print(
        "[PHASE A] Completed | "
        f"status={bundle.get('status', 'UNKNOWN')} | "
        f"valid_trades={report.get('valid_setup_count', 0)} | "
        f"invalid_trades={report.get('invalid_setup_count', 0)} | "
        f"candles={candle_total} | "
        f"decision_points={report.get('decision_point_count', 0)} | "
        f"validation={'OK' if validation.get('valid') else 'FAILED'} | "
        f"elapsed={elapsed:.2f}s",
        flush=True,
    )
    return bundle


# ============================================================================
# FUTURE DATASET COMPATIBILITY
# ============================================================================

def make_negative_times(*args: Any, **kwargs: Any) -> Any:
    """Delegate no-trade sample generation to the dataset module."""
    function, issue = _load_optional_engine_function("dataset", "make_negative_times")
    if function is None:
        raise NotImplementedError(issue or "Negative sample generation is not ready.")
    return function(*args, **kwargs)


def build_training_dataset(*args: Any, **kwargs: Any) -> Any:
    """Delegate labelled dataset construction to the dataset module."""
    function, issue = _load_optional_engine_function("dataset", "build_training_dataset")
    if function is None:
        raise NotImplementedError(issue or "Training dataset creation is not ready.")
    return function(*args, **kwargs)


# ============================================================================
# PUBLIC EXPORTS
# ============================================================================

__all__ = [
    "DATA_BUNDLE_SCHEMA_VERSION",
    "DECISION_TIMELINE_SCHEMA_VERSION",
    "DEFAULT_POINT_IN_TIME_CANDLE_LIMIT",
    "DEFAULT_NO_TRADE_SAMPLE_EVERY",
    "DEFAULT_NO_TRADE_EXCLUSION_SECONDS",
    "RESOLUTION_TIMEFRAME_FIELD",
    "PREDICTION_TIME_FIELD",
    "PREDICTED_PROBABILITY_FIELD",
    "ACTUAL_OUTCOME_FIELD",
    "END_TIME_FIELD",
    "DataBundleError",
    "Candle",
    "ManualZone",
    "UserSetup",
    "safe_market_folder",
    "safe_user_folder",
    "_resolve_ai_identity",
    "setup_path",
    "to_float",
    "parse_timestamp",
    "normalize_candles",
    "candles_available_at",
    "normalize_learning_setup",
    "normalize_learning_setups",
    "load_learning_setup_records",
    "load_learning_setups",
    "setup_time",
    "closest_setup",
    "collect_required_timeframes",
    "select_required_timeframes",
    "extract_manual_levels",
    "setup_input_record",
    "setup_prediction_record",
    "setup_result_record",
    "validate_training_data",
    "prepare_training_data",
    "make_negative_times",
    "build_training_dataset",
]
