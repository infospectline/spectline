"""Numerical Price Action analysis for the Spectline AI engine.

This module converts closed OHLCV candles into point-in-time-safe numerical
observations. It does not generate BUY, SELL, WAIT, entry, stop-loss or
take-profit decisions.
"""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from statistics import median
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

PRICE_ACTION_VERSION = "0.1-draft"
PRICE_ACTION_SCHEMA_VERSION = 1
PRICE_ACTION_IMPLEMENTATION_STATUS = "IMPLEMENTATION_DRAFT"
PRICE_ACTION_THEORY_STATUS = "THEORY_ONLY_NOT_IMPLEMENTATION"
ATR_METHOD = "SIMPLE_MOVING_AVERAGE_TRUE_RANGE"

try:
    from engine.settings import TIMEFRAME_SECONDS as _ENGINE_TIMEFRAME_SECONDS
except ImportError:
    try:
        from .settings import TIMEFRAME_SECONDS as _ENGINE_TIMEFRAME_SECONDS
    except ImportError:
        _ENGINE_TIMEFRAME_SECONDS = {
            "M1": 60,
            "M5": 5 * 60,
            "M15": 15 * 60,
            "M30": 30 * 60,
            "H1": 60 * 60,
            "H4": 4 * 60 * 60,
            "D1": 24 * 60 * 60,
            "W1": 7 * 24 * 60 * 60,
        }

TIMEFRAME_SECONDS: Dict[str, int] = dict(_ENGINE_TIMEFRAME_SECONDS)

# The order is part of the numeric output contract. Do not reorder fields
# without increasing PRICE_ACTION_SCHEMA_VERSION.
CANDLE_FEATURE_NAMES = (
    "candle_range_atr",
    "body_size_atr",
    "body_direction",
    "upper_wick_atr",
    "lower_wick_atr",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "close_location",
    "open_location",
    "gap_from_previous_close_atr",
)

CANDLE_TYPE_NAMES = (
    "bullish_candle",
    "bearish_candle",
    "doji_candidate",
    "inside_bar",
    "outside_bar",
)

PATTERN_NAMES = (
    "HAMMER_CANDIDATE",
    "SHOOTING_STAR_CANDIDATE",
    "PIN_BAR_CANDIDATE",
    "BULLISH_ENGULFING_CANDIDATE",
    "BEARISH_ENGULFING_CANDIDATE",
    "DOUBLE_TOP_CANDIDATE",
    "DOUBLE_BOTTOM_CANDIDATE",
    "HEAD_AND_SHOULDERS_CANDIDATE",
    "INVERSE_HEAD_AND_SHOULDERS_CANDIDATE",
    "TRIANGLE_CANDIDATE",
    "FLAG_CANDIDATE",
    "WEDGE_CANDIDATE",
)

PATTERN_STAGE_CODES = {
    "not_present": 0,
    "early_candidate": 1,
    "developing": 2,
    "completed_or_confirmed": 3,
    "invalidated": 4,
}

PRICE_BEHAVIOR_EVENT_NAMES = (
    "APPROACH",
    "TOUCH",
    "REJECTION",
    "BREAKTHROUGH",
    "FALSE_BREAKOUT",
    "CONSOLIDATION",
    "REVERSAL_CANDIDATE",
    "CONTINUATION_CANDIDATE",
)

PRICE_ACTION_DICTIONARY: Dict[str, Any] = {
    "title": "Price Action Dictionary",
    "version": PRICE_ACTION_VERSION,
    "schema_version": PRICE_ACTION_SCHEMA_VERSION,
    "status": PRICE_ACTION_IMPLEMENTATION_STATUS,
    "sections": {
        "01_CANDLESTICK_STRUCTURE": "Candlestick Structure",
        "02_MARKET_STRUCTURE": "Market Structure",
        "03_SUPPORT_RESISTANCE": "Support / Resistance",
        "04_PRICE_ACTION_PATTERNS": "Price Action Patterns",
        "05_PRICE_BEHAVIOR": "Price Behavior",
        "06_MARKET_CONTEXT": "Market Context",
        "07_ROLLING_MEMORY": "Rolling Memory",
        "08_PATTERN_DEVELOPMENT": "Pattern Development",
    },
    "pattern_ids": list(PATTERN_NAMES),
    "pattern_stage_codes": dict(PATTERN_STAGE_CODES),
    "price_behavior_event_ids": list(PRICE_BEHAVIOR_EVENT_NAMES),
    "numeric_only": True,
    "patterns_are_trade_signals": False,
    "causal_only": True,
    "implementation_status": PRICE_ACTION_IMPLEMENTATION_STATUS,
    "theory_document_status": PRICE_ACTION_THEORY_STATUS,
    "atr_method": ATR_METHOD,
}

# Fixed-width features intended for the numerical model. Unknown or unavailable
# values are represented by a zero value AND a zero validity mask.
PRICE_ACTION_FORMULAS: Dict[str, str] = {
    "candle_range": "R_t = H_t - L_t",
    "body_size": "B_t = abs(C_t - O_t)",
    "body_direction": "D_t = sign(C_t - O_t)",
    "upper_wick": "UW_t = H_t - max(O_t, C_t)",
    "lower_wick": "LW_t = min(O_t, C_t) - L_t",
    "body_ratio": "B_t / max(R_t, epsilon)",
    "upper_wick_ratio": "UW_t / max(R_t, epsilon)",
    "lower_wick_ratio": "LW_t / max(R_t, epsilon)",
    "close_location": "(C_t - L_t) / max(R_t, epsilon)",
    "open_location": "(O_t - L_t) / max(R_t, epsilon)",
    "gap_from_previous_close": "G_t = O_t - C_(t-1)",
    "price_distance_normalization": "(PriceA - PriceB) / max(ATR_t, epsilon)",
    "price_size_normalization": "abs(Value) / max(ATR_t, epsilon)",
    "true_range": "TR_t = max(H_t - L_t, abs(H_t - C_(t-1)), abs(L_t - C_(t-1)))",
    "atr": "ATR_t = mean(TR over the configured trailing ATR window)",
    "swing_high": "H_i >= max(left_highs) and H_i > max(right_highs)",
    "swing_low": "L_i <= min(left_lows) and L_i < min(right_lows)",
    "higher_high": "(HighSwing_new - HighSwing_prev) / max(ATR_at_comparison, epsilon) > 0",
    "lower_high": "(HighSwing_new - HighSwing_prev) / max(ATR_at_comparison, epsilon) < 0",
    "higher_low": "(LowSwing_new - LowSwing_prev) / max(ATR_at_comparison, epsilon) > 0",
    "lower_low": "(LowSwing_new - LowSwing_prev) / max(ATR_at_comparison, epsilon) < 0",
    "uptrend_candidate": "Confirmed swing highs form HH and confirmed swing lows form HL",
    "downtrend_candidate": "Confirmed swing highs form LH and confirmed swing lows form LL",
    "support_resistance_distance": "(C_t - LevelCenter) / max(ATR_t, epsilon)",
    "zone_width": "(ZoneUpper - ZoneLower) / max(ATR_t, epsilon)",
    "hammer_candidate": "lower_wick/body >= lower_wick_body_min and upper_wick/body <= upper_wick_body_max and close_location >= close_location_min and body_ratio <= body_ratio_max",
    "shooting_star_candidate": "upper_wick/body >= upper_wick_body_min and lower_wick/body <= lower_wick_body_max and close_location <= close_location_max and body_ratio <= body_ratio_max",
    "pin_bar_candidate": "Dominant_wick/body >= dominant_wick_body_min and opposite_wick/body <= opposite_wick_body_max with close location on the opposite side of the dominant wick",
    "bullish_engulfing_candidate": "Previous body bearish; current body bullish; current body interval encloses previous body interval",
    "bearish_engulfing_candidate": "Previous body bullish; current body bearish; current body interval encloses previous body interval",
    "double_top_candidate": "abs(HighSwing_2 - HighSwing_1) / ATR <= top_similarity_tolerance_atr and an intermediate swing low exists",
    "double_bottom_candidate": "abs(LowSwing_2 - LowSwing_1) / ATR <= bottom_similarity_tolerance_atr and an intermediate swing high exists",
    "head_and_shoulders_candidate": "Three swing highs with a higher head, similar shoulders and two intervening neckline lows; close below neckline confirms completion",
    "inverse_head_and_shoulders_candidate": "Three swing lows with a lower head, similar shoulders and two intervening neckline highs; close above neckline confirms completion",
    "triangle_candidate": "Upper and lower swing boundaries converge; width contracts over the observed structure",
    "flag_candidate": "A qualifying impulse is followed by a shorter consolidation or a mild counter-direction channel",
    "wedge_candidate": "Upper and lower boundaries converge while sharing the same general slope direction",
    "breakout": "Close crosses a defined level boundary by the configured ATR buffer",
    "retest": "After breakout, price returns within configured level tolerance and closes on the breakout side",
    "false_breakout": "After a confirmed breakout, a later close returns to the original side of the boundary",
    "consolidation": "Window range/volatility contracts and normalized regression slope remains within configured limits",
    "inside_bar": "H_t <= H_(t-1) and L_t >= L_(t-1)",
    "outside_bar": "H_t >= H_(t-1) and L_t <= L_(t-1), with at least one strict inequality",
    "momentum": "Sum of normalized returns over the configured trailing window",
    "trend_strength": "abs(sum(normalized_returns)) / max(sum(abs(normalized_returns)), epsilon)",
}

PRICE_ACTION_FEATURE_NAMES = (
    *CANDLE_FEATURE_NAMES,
    "type_bullish_candle",
    "type_bearish_candle",
    "type_doji_candidate",
    "type_inside_bar",
    "type_outside_bar",
    "atr_warmup_complete",
    "market_higher_high",
    "market_lower_high",
    "market_higher_low",
    "market_lower_low",
    "market_uptrend_candidate",
    "market_downtrend_candidate",
    "market_range_candidate",
    "nearest_support_distance_atr",
    "nearest_resistance_distance_atr",
    "nearest_support_width_atr",
    "nearest_resistance_width_atr",
    "nearest_support_touch_count",
    "nearest_resistance_touch_count",
    "nearest_support_is_manual",
    "nearest_resistance_is_manual",
    "volatility_ratio",
    "momentum_atr",
    "trend_strength",
    "consolidation_range_atr",
    "consolidation_atr_ratio",
    "session_hour_sin",
    "session_hour_cos",
    "volume_ratio",
    "tick_volume_ratio",
    "spread_atr",
    *(f"pattern_{name.lower()}_presence" for name in PATTERN_NAMES),
    *(f"event_{name.lower()}" for name in PRICE_BEHAVIOR_EVENT_NAMES),
)

USER_PROFILE_FEATURE_NAMES = (
    "trade_count",
    "long_trade_ratio",
    "short_trade_ratio",
    "trend_context_ratio",
    "range_context_ratio",
    "counter_trend_ratio",
    "support_entry_ratio",
    "resistance_entry_ratio",
    "pattern_context_ratio",
    "mean_observed_rr",
    "median_trade_interval_seconds",
    *(f"timeframe_{timeframe.lower()}_ratio" for timeframe in TIMEFRAME_SECONDS),
    *(f"pattern_{pattern_name.lower()}_entry_ratio" for pattern_name in PATTERN_NAMES),
)

PRICE_ACTION_DICTIONARY["formulas"] = dict(PRICE_ACTION_FORMULAS)
PRICE_ACTION_DICTIONARY["feature_names"] = list(PRICE_ACTION_FEATURE_NAMES)
PRICE_ACTION_DICTIONARY["user_profile_feature_names"] = list(USER_PROFILE_FEATURE_NAMES)


# ============================================================================
# ERRORS AND DATA TYPES
# ============================================================================

class PriceActionError(RuntimeError):
    """Base exception for Price Action analysis errors."""


class PriceActionValidationError(PriceActionError, ValueError):
    """Raised when input data or configuration violates the data contract."""


@dataclass(frozen=True)
class PriceActionConfig:
    """Configurable Price Action parameters.

    Parameters whose final thresholds are not defined by the theory document
    remain None. A detector that needs one of those thresholds reports an
    unavailable result instead of silently inventing a threshold.

    ATR period and pivot left/right windows follow the current engine defaults
    in engine/features.py. They can be overridden when the project later agrees
    on a different shared convention.
    """

    atr_period: int = 14
    swing_left_bars: int = 3
    swing_right_bars: int = 3
    trend_min_swings: Optional[int] = None
    breakout_buffer_atr: Optional[float] = None
    retest_tolerance_atr: Optional[float] = None
    retest_max_bars: Optional[int] = None
    level_clustering_tolerance_atr: Optional[float] = None
    touch_separation_bars: Optional[int] = None
    rejection_min_move_atr: Optional[float] = None
    doji_body_ratio_max: Optional[float] = None
    hammer_lower_wick_body_min: Optional[float] = None
    hammer_upper_wick_body_max: Optional[float] = None
    hammer_close_location_min: Optional[float] = None
    hammer_body_ratio_max: Optional[float] = None
    shooting_star_upper_wick_body_min: Optional[float] = None
    shooting_star_lower_wick_body_max: Optional[float] = None
    shooting_star_close_location_max: Optional[float] = None
    shooting_star_body_ratio_max: Optional[float] = None
    pin_bar_dominant_wick_body_min: Optional[float] = None
    pin_bar_opposite_wick_body_max: Optional[float] = None
    pin_bar_close_location_min: Optional[float] = None
    pin_bar_close_location_max: Optional[float] = None
    double_top_similarity_tolerance_atr: Optional[float] = None
    double_bottom_similarity_tolerance_atr: Optional[float] = None
    double_pattern_min_bars: Optional[int] = None
    double_pattern_max_bars: Optional[int] = None
    head_min_height_atr: Optional[float] = None
    shoulder_similarity_tolerance_atr: Optional[float] = None
    flag_impulse_min_move_atr: Optional[float] = None
    flag_max_retracement_ratio: Optional[float] = None
    consolidation_window: Optional[int] = None
    consolidation_atr_ratio_max: Optional[float] = None
    consolidation_slope_max_atr: Optional[float] = None
    momentum_window: Optional[int] = None
    short_context_length: Optional[int] = None
    medium_context_length: Optional[int] = None
    long_context_length: Optional[int] = None
    volume_reference_window: Optional[int] = None
    session_timezone: Optional[str] = None
    session_windows: Optional[Mapping[str, Tuple[int, int]]] = None

    def __post_init__(self) -> None:
        positive_integer_fields = (
            "atr_period",
            "swing_left_bars",
            "swing_right_bars",
        )
        optional_positive_integer_fields = (
            "trend_min_swings",
            "retest_max_bars",
            "touch_separation_bars",
            "double_pattern_min_bars",
            "double_pattern_max_bars",
            "consolidation_window",
            "momentum_window",
            "short_context_length",
            "medium_context_length",
            "long_context_length",
            "volume_reference_window",
        )

        for field_name in positive_integer_fields:
            value = getattr(self, field_name)
            integer = _finite_int(value)
            if integer is None or integer < 1:
                raise PriceActionValidationError(
                    f"{field_name} must be a positive integer."
                )

        for field_name in optional_positive_integer_fields:
            value = getattr(self, field_name)
            if value is None:
                continue
            integer = _finite_int(value)
            minimum = 2 if field_name == "trend_min_swings" else 1
            if integer is None or integer < minimum:
                raise PriceActionValidationError(
                    f"{field_name} must be None or an integer >= {minimum}."
                )

        if (
            self.double_pattern_min_bars is not None
            and self.double_pattern_max_bars is not None
            and self.double_pattern_min_bars > self.double_pattern_max_bars
        ):
            raise PriceActionValidationError(
                "double_pattern_min_bars cannot exceed double_pattern_max_bars."
            )

        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if value is None or field_name in positive_integer_fields:
                continue
            if field_name in optional_positive_integer_fields:
                continue
            if field_name in {"session_timezone", "session_windows"}:
                continue
            number = _finite_float(value)
            if number is None:
                raise PriceActionValidationError(
                    f"{field_name} must be a finite number or None."
                )
            if number < 0.0:
                raise PriceActionValidationError(
                    f"{field_name} cannot be negative."
                )
            if "close_location" in field_name or "body_ratio" in field_name or "retracement_ratio" in field_name:
                if number > 1.0:
                    raise PriceActionValidationError(
                        f"{field_name} must be between 0 and 1."
                    )

        if self.session_timezone is not None:
            try:
                ZoneInfo(str(self.session_timezone))
            except (ZoneInfoNotFoundError, ValueError) as error:
                raise PriceActionValidationError(
                    "session_timezone must be a valid IANA timezone."
                ) from error

        if self.session_windows is not None:
            if not isinstance(self.session_windows, Mapping):
                raise PriceActionValidationError("session_windows must be a mapping.")
            for name, hours in self.session_windows.items():
                if (
                    not isinstance(name, str)
                    or isinstance(hours, (str, bytes))
                    or not isinstance(hours, Sequence)
                    or len(hours) != 2
                    or any(_finite_int(hour) is None or not 0 <= int(hour) <= 23 for hour in hours)
                ):
                    raise PriceActionValidationError(
                        "Each session window must contain a name and two hours in [0, 23]."
                    )

    @classmethod
    def from_mapping(cls, values: Optional[Mapping[str, Any]]) -> "PriceActionConfig":
        """Build a config from a mapping while rejecting unknown parameters."""
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise PriceActionValidationError("config must be a mapping or None.")
        known = set(cls.__dataclass_fields__)
        unknown = set(values) - known
        if unknown:
            names = ", ".join(sorted(str(name) for name in unknown))
            raise PriceActionValidationError(f"Unknown Price Action parameters: {names}.")
        return cls(**dict(values))

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible parameter mapping."""
        result = asdict(self)
        if result.get("session_windows") is not None:
            result["session_windows"] = {
                str(name): [int(hours[0]), int(hours[1])]
                for name, hours in result["session_windows"].items()
            }
        return result


# ============================================================================
# BASIC NUMERICAL HELPERS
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
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def _safe_ratio(numerator: float, denominator: float) -> Optional[float]:
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return None
    if abs(denominator) <= 1e-12:
        return None
    return float(numerator / denominator)


def _clip(value: Any, lower: float = -100.0, upper: float = 100.0) -> Optional[float]:
    number = _finite_float(value)
    if number is None:
        return None
    return float(min(max(number, lower), upper))


def _get_value(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _timestamp_value(value: Any, field_name: str) -> int:
    timestamp = _finite_int(value)
    if timestamp is None:
        raise PriceActionValidationError(
            f"{field_name} must be a finite Unix timestamp in seconds."
        )
    return timestamp


def _timeframe_name(timeframe: Any) -> str:
    normalized = str(timeframe).strip().upper()
    if normalized not in TIMEFRAME_SECONDS:
        raise PriceActionValidationError(
            f"Unsupported timeframe: {normalized or '<empty>'}."
        )
    return normalized


def _normalise_candle(candle: Any, index: int) -> Dict[str, Any]:
    timestamp_value = _get_value(candle, "time")
    if timestamp_value is None:
        timestamp_value = _get_value(candle, "timestamp")
    timestamp = _finite_int(timestamp_value)

    values = {
        name: _finite_float(_get_value(candle, name))
        for name in ("open", "high", "low", "close")
    }
    if timestamp is None:
        raise PriceActionValidationError(
            f"Candle at index {index} has an invalid time/timestamp."
        )
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise PriceActionValidationError(
            f"Candle at index {index} has invalid OHLC fields: {', '.join(missing)}."
        )

    open_price = float(values["open"])
    high_price = float(values["high"])
    low_price = float(values["low"])
    close_price = float(values["close"])
    if high_price < max(open_price, close_price, low_price):
        raise PriceActionValidationError(
            f"Candle at index {index} violates High >= max(Open, Close, Low)."
        )
    if low_price > min(open_price, close_price, high_price):
        raise PriceActionValidationError(
            f"Candle at index {index} violates Low <= min(Open, Close, High)."
        )

    volume = _finite_float(_get_value(candle, "volume"))
    tick_volume = _finite_float(_get_value(candle, "tick_volume"))
    spread = _finite_float(_get_value(candle, "spread"))
    if volume is not None and volume < 0.0:
        volume = None
    if tick_volume is not None and tick_volume < 0.0:
        tick_volume = None
    if spread is not None and spread < 0.0:
        spread = None

    return {
        "time": int(timestamp),
        "open": open_price,
        "high": high_price,
        "low": low_price,
        "close": close_price,
        "volume": volume,
        "tick_volume": tick_volume,
        "spread": spread,
        "source_index": index,
        "valid": True,
    }


def _normalise_candles(
    candles: Sequence[Any],
    timeframe: str,
    calculated_at: Optional[int],
) -> List[Dict[str, Any]]:
    if isinstance(candles, (str, bytes)) or not isinstance(candles, Sequence):
        raise PriceActionValidationError("candles must be a chronological sequence.")

    duration = TIMEFRAME_SECONDS[timeframe]
    records: List[Dict[str, Any]] = []
    previous_time: Optional[int] = None
    for index, raw_candle in enumerate(candles):
        record = _normalise_candle(raw_candle, index)
        if previous_time is not None and record["time"] - previous_time < duration:
            raise PriceActionValidationError(
                "Candle timestamps must be chronological and non-overlapping for the selected timeframe."
            )
        previous_time = int(record["time"])
        if calculated_at is not None and int(record["time"]) + duration > calculated_at:
            continue
        records.append(record)
    return records


def _true_range_series(records: Sequence[Mapping[str, Any]]) -> List[float]:
    values: List[float] = []
    previous_close: Optional[float] = None
    for candle in records:
        high = float(candle["high"])
        low = float(candle["low"])
        if previous_close is None:
            true_range = max(high - low, 0.0)
        else:
            true_range = max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
                0.0,
            )
        values.append(float(true_range))
        previous_close = float(candle["close"])
    return values


def _atr_series(
    records: Sequence[Mapping[str, Any]],
    period: int,
) -> List[float]:
    """Calculate the same simple rolling ATR convention used by features.py."""
    true_ranges = _true_range_series(records)
    result: List[float] = []
    for index in range(len(true_ranges)):
        start = max(0, index - period + 1)
        value = float(np.mean(true_ranges[start:index + 1]))
        result.append(max(value, 1e-12))
    return result


def _normalised_candle_features(
    records: Sequence[Mapping[str, Any]],
    atr_values: Sequence[float],
    atr_period: int,
) -> List[Dict[str, Optional[float]]]:
    features: List[Dict[str, Optional[float]]] = []
    for index, candle in enumerate(records):
        open_price = float(candle["open"])
        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])
        candle_range = high - low
        body = abs(close - open_price)
        upper_wick = high - max(open_price, close)
        lower_wick = min(open_price, close) - low
        atr = max(float(atr_values[index]), 1e-12)
        previous_close = (
            float(records[index - 1]["close"])
            if index > 0
            else None
        )

        values: Dict[str, Optional[float]] = {
            "candle_range_atr": candle_range / atr,
            "body_size_atr": body / atr,
            "body_direction": float(1 if close > open_price else -1 if close < open_price else 0),
            "upper_wick_atr": upper_wick / atr,
            "lower_wick_atr": lower_wick / atr,
            "body_ratio": _safe_ratio(body, candle_range),
            "upper_wick_ratio": _safe_ratio(upper_wick, candle_range),
            "lower_wick_ratio": _safe_ratio(lower_wick, candle_range),
            "close_location": _safe_ratio(close - low, candle_range),
            "open_location": _safe_ratio(open_price - low, candle_range),
            "gap_from_previous_close_atr": (
                (open_price - previous_close) / atr
                if previous_close is not None
                else None
            ),
            "atr_warmup_complete": float(index + 1 >= atr_period),
        }
        features.append(values)
    return features


def _pattern_thresholds_available(*values: Optional[float]) -> bool:
    return all(value is not None for value in values)


def _linear_slope(values: Sequence[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    x = np.arange(len(values), dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(y)):
        return None
    x_centered = x - float(np.mean(x))
    denominator = float(np.dot(x_centered, x_centered))
    if denominator <= 0.0:
        return None
    return float(np.dot(x_centered, y - float(np.mean(y))) / denominator)


def _regression_line(
    x_values: Sequence[float],
    y_values: Sequence[float],
) -> Tuple[Optional[float], Optional[float]]:
    if len(x_values) != len(y_values) or len(x_values) < 2:
        return None, None
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None, None
    x_centered = x - float(np.mean(x))
    denominator = float(np.dot(x_centered, x_centered))
    if denominator <= 0.0:
        return None, None
    slope = float(np.dot(x_centered, y - float(np.mean(y))) / denominator)
    intercept = float(np.mean(y) - slope * np.mean(x))
    return slope, intercept


def _event_value(evaluated: bool, value: bool) -> Optional[bool]:
    return bool(value) if evaluated else None


def _value_and_mask(value: Optional[float]) -> Tuple[float, float]:
    if value is None or not math.isfinite(float(value)):
        return 0.0, 0.0
    return float(value), 1.0


# ============================================================================
# CANDLESTICK STRUCTURE
# ============================================================================

def _classify_candles(
    records: Sequence[Mapping[str, Any]],
    candle_features: Sequence[Mapping[str, Optional[float]]],
    config: PriceActionConfig,
) -> List[Dict[str, Optional[bool]]]:
    results: List[Dict[str, Optional[bool]]] = []
    for index, candle in enumerate(records):
        feature = candle_features[index]
        direction = float(feature["body_direction"] or 0.0)
        current_high = float(candle["high"])
        current_low = float(candle["low"])
        previous = records[index - 1] if index > 0 else None

        doji_value: Optional[bool] = None
        if config.doji_body_ratio_max is not None and feature["body_ratio"] is not None:
            doji_value = float(feature["body_ratio"]) <= config.doji_body_ratio_max

        results.append(
            {
                "BULLISH_CANDLE": direction > 0.0,
                "BEARISH_CANDLE": direction < 0.0,
                "DOJI_CANDIDATE": doji_value,
                "INSIDE_BAR": (
                    current_high <= float(previous["high"])
                    and current_low >= float(previous["low"])
                    if previous is not None
                    else None
                ),
                "OUTSIDE_BAR": (
                    current_high >= float(previous["high"])
                    and current_low <= float(previous["low"])
                    and (
                        current_high > float(previous["high"])
                        or current_low < float(previous["low"])
                    )
                    if previous is not None
                    else None
                ),
            }
        )
    return results


# ============================================================================
# MARKET STRUCTURE
# ============================================================================

def _detect_pivots(
    records: Sequence[Mapping[str, Any]],
    atr_values: Sequence[float],
    timeframe: str,
    config: PriceActionConfig,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    left = config.swing_left_bars
    right = config.swing_right_bars
    required = left + right + 1
    duration = TIMEFRAME_SECONDS[timeframe]
    confirmed: List[Dict[str, Any]] = []
    provisional: List[Dict[str, Any]] = []

    if len(records) >= required:
        for index in range(left, len(records) - right):
            candle = records[index]
            left_window = records[index - left:index]
            right_window = records[index + 1:index + right + 1]
            left_high = max(float(item["high"]) for item in left_window)
            right_high = max(float(item["high"]) for item in right_window)
            left_low = min(float(item["low"]) for item in left_window)
            right_low = min(float(item["low"]) for item in right_window)
            confirmation_index = index + right
            recognized_at = int(records[confirmation_index]["time"]) + duration
            pivot_atr = max(float(atr_values[index]), 1e-12)

            if float(candle["high"]) >= left_high and float(candle["high"]) > right_high:
                prominence = max(
                    float(candle["high"]) - max(left_high, right_high),
                    0.0,
                )
                confirmed.append(
                    {
                        "pivot_type": "HIGH",
                        "price": float(candle["high"]),
                        "pivot_time": int(candle["time"]),
                        "pivot_index": index,
                        "recognition_time": recognized_at,
                        "confirmation_index": confirmation_index,
                        "atr_at_pivot": pivot_atr,
                        "prominence_atr": prominence / pivot_atr,
                        "confirmed": True,
                        "provisional": False,
                    }
                )

            if float(candle["low"]) <= left_low and float(candle["low"]) < right_low:
                prominence = max(
                    min(left_low, right_low) - float(candle["low"]),
                    0.0,
                )
                confirmed.append(
                    {
                        "pivot_type": "LOW",
                        "price": float(candle["low"]),
                        "pivot_time": int(candle["time"]),
                        "pivot_index": index,
                        "recognition_time": recognized_at,
                        "confirmation_index": confirmation_index,
                        "atr_at_pivot": pivot_atr,
                        "prominence_atr": prominence / pivot_atr,
                        "confirmed": True,
                        "provisional": False,
                    }
                )

    # The latest candle can only be a provisional candidate because no right-
    # hand confirmation candles are available yet.
    if len(records) > left:
        index = len(records) - 1
        candle = records[index]
        left_window = records[index - left:index]
        left_high = max(float(item["high"]) for item in left_window)
        left_low = min(float(item["low"]) for item in left_window)
        pivot_atr = max(float(atr_values[index]), 1e-12)
        if float(candle["high"]) >= left_high:
            provisional.append(
                {
                    "pivot_type": "HIGH",
                    "price": float(candle["high"]),
                    "pivot_time": int(candle["time"]),
                    "pivot_index": index,
                    "recognition_time": int(candle["time"]) + duration,
                    "confirmation_index": None,
                    "atr_at_pivot": pivot_atr,
                    "prominence_atr": max(float(candle["high"]) - left_high, 0.0) / pivot_atr,
                    "confirmed": False,
                    "provisional": True,
                }
            )
        if float(candle["low"]) <= left_low:
            provisional.append(
                {
                    "pivot_type": "LOW",
                    "price": float(candle["low"]),
                    "pivot_time": int(candle["time"]),
                    "pivot_index": index,
                    "recognition_time": int(candle["time"]) + duration,
                    "confirmation_index": None,
                    "atr_at_pivot": pivot_atr,
                    "prominence_atr": max(left_low - float(candle["low"]), 0.0) / pivot_atr,
                    "confirmed": False,
                    "provisional": True,
                }
            )

    confirmed.sort(key=lambda item: (item["pivot_index"], item["pivot_type"]))
    provisional.sort(key=lambda item: (item["pivot_index"], item["pivot_type"]))
    return confirmed, provisional


def _build_swings(pivots: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    swings: List[Dict[str, Any]] = []
    for pivot in pivots:
        current = dict(pivot)
        if swings and int(current["pivot_index"]) == int(swings[-1]["pivot_index"]):
            # A wide candle may be both a local high and low. Keep both in the
            # pivot list, but do not force an arbitrary order into swing logic.
            continue
        if not swings:
            swings.append(current)
            continue
        previous = swings[-1]
        if current["pivot_type"] == previous["pivot_type"]:
            more_extreme = (
                float(current["price"]) > float(previous["price"])
                if current["pivot_type"] == "HIGH"
                else float(current["price"]) < float(previous["price"])
            )
            if more_extreme:
                swings[-1] = current
            continue
        current["move_from_previous"] = float(current["price"]) - float(previous["price"])
        reference_atr = max(
            float(current.get("atr_at_pivot", 0.0)),
            float(previous.get("atr_at_pivot", 0.0)),
            1e-12,
        )
        current["move_from_previous_atr"] = abs(
            float(current["price"]) - float(previous["price"])
        ) / reference_atr
        swings.append(current)
    return swings


def _market_structure(
    records: Sequence[Mapping[str, Any]],
    pivots: Sequence[Mapping[str, Any]],
    swings: Sequence[Mapping[str, Any]],
    config: PriceActionConfig,
) -> Dict[str, Any]:
    highs = [item for item in swings if item["pivot_type"] == "HIGH"]
    lows = [item for item in swings if item["pivot_type"] == "LOW"]

    relations: List[Dict[str, Any]] = []
    for values, higher_name, lower_name in (
        (highs, "HIGHER_HIGH", "LOWER_HIGH"),
        (lows, "HIGHER_LOW", "LOWER_LOW"),
    ):
        if len(values) >= 2:
            previous = values[-2]
            current = values[-1]
            delta = float(current["price"]) - float(previous["price"])
            atr = max(
                float(current.get("atr_at_pivot", 0.0)),
                float(previous.get("atr_at_pivot", 0.0)),
                1e-12,
            )
            relation = higher_name if delta > 0.0 else lower_name if delta < 0.0 else "EQUAL"
            relations.append(
                {
                    "type": relation,
                    "previous_price": float(previous["price"]),
                    "current_price": float(current["price"]),
                    "delta_atr": delta / atr,
                    "previous_time": int(previous["pivot_time"]),
                    "current_time": int(current["pivot_time"]),
                    "recognized_at": int(current["recognition_time"]),
                }
            )

    uptrend: Optional[bool] = None
    downtrend: Optional[bool] = None
    range_candidate: Optional[bool] = None
    required_swings = config.trend_min_swings
    if required_swings is not None:
        if len(highs) >= required_swings and len(lows) >= required_swings:
            recent_highs = highs[-required_swings:]
            recent_lows = lows[-required_swings:]
            uptrend = all(
                float(recent_highs[index]["price"]) > float(recent_highs[index - 1]["price"])
                for index in range(1, len(recent_highs))
            ) and all(
                float(recent_lows[index]["price"]) > float(recent_lows[index - 1]["price"])
                for index in range(1, len(recent_lows))
            )
            downtrend = all(
                float(recent_highs[index]["price"]) < float(recent_highs[index - 1]["price"])
                for index in range(1, len(recent_highs))
            ) and all(
                float(recent_lows[index]["price"]) < float(recent_lows[index - 1]["price"])
                for index in range(1, len(recent_lows))
            )
            range_candidate = not uptrend and not downtrend

    high_relation = next(
        (item["type"] for item in relations if item["type"] in {"HIGHER_HIGH", "LOWER_HIGH", "EQUAL"}),
        None,
    )
    low_relation = next(
        (item["type"] for item in relations if item["type"] in {"HIGHER_LOW", "LOWER_LOW", "EQUAL"}),
        None,
    )
    return {
        "pivots": [dict(item) for item in pivots],
        "swings": [dict(item) for item in swings],
        "relations": relations,
        "higher_high": None if high_relation is None else high_relation == "HIGHER_HIGH",
        "lower_high": None if high_relation is None else high_relation == "LOWER_HIGH",
        "higher_low": None if low_relation is None else low_relation == "HIGHER_LOW",
        "lower_low": None if low_relation is None else low_relation == "LOWER_LOW",
        "uptrend_candidate": uptrend,
        "downtrend_candidate": downtrend,
        "range_candidate": range_candidate,
        "required_trend_swings": required_swings,
    }


# ============================================================================
# SUPPORT AND RESISTANCE
# ============================================================================

def _evaluate_single_level_events(
    records: Sequence[Mapping[str, Any]],
    level: Mapping[str, Any],
    atr_values: Sequence[float],
    config: PriceActionConfig,
) -> Dict[str, Optional[bool]]:
    """Evaluate level events without using candles after the current cutoff."""
    if not records:
        return {
            "APPROACH": None,
            "TOUCH": None,
            "REJECTION": None,
            "BROKEN_LEVEL": None,
            "RETESTED_LEVEL": None,
            "FALSE_BREAKOUT": None,
            "FLIPPED_ROLE_CANDIDATE": None,
        }

    current = records[-1]
    previous = records[-2] if len(records) >= 2 else None
    lower = float(level["lower"])
    upper = float(level["upper"])
    center = float(level["center"])
    source_type = str(level["source_type"])
    atr = max(float(atr_values[-1]), 1e-12)
    touched = float(current["high"]) >= lower and float(current["low"]) <= upper

    approach: Optional[bool] = None
    if previous is not None:
        approach = abs(float(current["close"]) - center) < abs(float(previous["close"]) - center)

    rejection: Optional[bool] = None
    if config.rejection_min_move_atr is not None and touched:
        move_atr = (
            (float(current["close"]) - upper) / atr
            if source_type == "LOW"
            else (lower - float(current["close"])) / atr
        )
        rejection = move_atr >= config.rejection_min_move_atr
    elif config.rejection_min_move_atr is not None:
        rejection = False

    broken: Optional[bool] = None
    retested: Optional[bool] = None
    false_breakout: Optional[bool] = None
    if config.breakout_buffer_atr is not None:
        buffer = config.breakout_buffer_atr * atr
        broken = (
            float(current["close"]) > upper + buffer
            if source_type == "HIGH"
            else float(current["close"]) < lower - buffer
        )
        false_breakout = False
        retested = False

        tolerance = (
            config.retest_tolerance_atr * atr
            if config.retest_tolerance_atr is not None
            else None
        )
        latest_start = 0
        if config.retest_max_bars is not None:
            latest_start = max(0, len(records) - config.retest_max_bars - 1)

        for breakout_index in range(latest_start, len(records) - 1):
            breakout_candle = records[breakout_index]
            breakout_atr = max(float(atr_values[breakout_index]), 1e-12)
            breakout_buffer = config.breakout_buffer_atr * breakout_atr
            if source_type == "HIGH":
                prior_breakout = float(breakout_candle["close"]) > upper + breakout_buffer
                returned_to_original_side = float(current["close"]) <= upper
                retest_from_above = (
                    tolerance is not None
                    and float(current["low"]) <= upper + tolerance
                    and float(current["close"]) >= upper
                )
            else:
                prior_breakout = float(breakout_candle["close"]) < lower - breakout_buffer
                returned_to_original_side = float(current["close"]) >= lower
                retest_from_above = (
                    tolerance is not None
                    and float(current["high"]) >= lower - tolerance
                    and float(current["close"]) <= lower
                )
            if prior_breakout and returned_to_original_side:
                false_breakout = True
            if prior_breakout and retest_from_above:
                retested = True

        if config.retest_tolerance_atr is None or config.retest_max_bars is None:
            retested = None

    return {
        "APPROACH": approach,
        "TOUCH": touched,
        "REJECTION": rejection,
        "BROKEN_LEVEL": broken,
        "RETESTED_LEVEL": retested,
        "FALSE_BREAKOUT": false_breakout,
        "FLIPPED_ROLE_CANDIDATE": retested,
    }


def _cluster_levels(
    pivots: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    atr_values: Sequence[float],
    config: PriceActionConfig,
) -> List[Dict[str, Any]]:
    levels: List[Dict[str, Any]] = []
    tolerance = config.level_clustering_tolerance_atr

    for pivot in pivots:
        pivot_type = str(pivot["pivot_type"])
        price = float(pivot["price"])
        atr = max(float(pivot.get("atr_at_pivot", 0.0)), 1e-12)
        matching: Optional[Dict[str, Any]] = None
        if tolerance is not None:
            for level in levels:
                if level["source_type"] != pivot_type:
                    continue
                distance_atr = abs(price - float(level["center"])) / atr
                if distance_atr <= tolerance:
                    matching = level
                    break

        if matching is None:
            levels.append(
                {
                    "source": "automatic",
                    "source_type": pivot_type,
                    "members": [dict(pivot)],
                    "center": price,
                    "lower": price,
                    "upper": price,
                    "first_time": int(pivot["pivot_time"]),
                    "last_time": int(pivot["pivot_time"]),
                }
            )
        else:
            matching["members"].append(dict(pivot))
            prices = [float(item["price"]) for item in matching["members"]]
            matching["center"] = float(median(prices))
            matching["lower"] = min(prices)
            matching["upper"] = max(prices)
            matching["first_time"] = min(
                int(item["pivot_time"]) for item in matching["members"]
            )
            matching["last_time"] = max(
                int(item["pivot_time"]) for item in matching["members"]
            )

    if not records:
        return []

    latest = records[-1]
    latest_close = float(latest["close"])
    latest_atr = max(float(atr_values[-1]), 1e-12)
    latest_time = int(latest["time"])

    for index, level in enumerate(levels):
        lower = float(level["lower"])
        upper = float(level["upper"])
        center = float(level["center"])
        hits: List[int] = []
        last_episode_start: Optional[int] = None
        previous_candle_touched = False
        required_gap = config.touch_separation_bars or 1
        for candle_index, candle in enumerate(records):
            intersects = (
                float(candle["high"]) >= lower
                and float(candle["low"]) <= upper
            )
            if intersects and not previous_candle_touched:
                if (
                    last_episode_start is None
                    or candle_index - last_episode_start >= required_gap
                ):
                    hits.append(candle_index)
                    last_episode_start = candle_index
            previous_candle_touched = intersects

        reaction_moves: List[float] = []
        for hit_index in hits:
            later = records[hit_index + 1:]
            if not later:
                continue
            if level["source_type"] == "LOW":
                move = max(float(item["high"]) for item in later) - center
            else:
                move = center - min(float(item["low"]) for item in later)
            reaction_moves.append(max(move, 0.0) / latest_atr)

        distance_atr = (latest_close - center) / latest_atr
        width_atr = (upper - lower) / latest_atr
        penetration = max(
            max(upper - float(candle["low"]), float(candle["high"]) - lower, 0.0)
            for candle in records
            if float(candle["high"]) >= lower and float(candle["low"]) <= upper
        ) if hits else 0.0

        if level["source_type"] == "LOW":
            state = "active_support" if latest_close > upper else "inside_zone" if lower <= latest_close <= upper else "candidate"
        else:
            state = "active_resistance" if latest_close < lower else "inside_zone" if lower <= latest_close <= upper else "candidate"

        level_events = _evaluate_single_level_events(records, level, atr_values, config)
        if level_events.get("BROKEN_LEVEL") is True:
            state = "broken"
        if level_events.get("RETESTED_LEVEL") is True:
            state = "flipped_role_candidate"

        level.update(
            {
                "level_id": f"{level['source_type'].lower()}_{index}",
                "source": "automatic",
                "width": upper - lower,
                "width_atr": width_atr,
                "distance_to_level_atr": distance_atr,
                "level_age_bars": max(
                    len(records) - 1 - max(int(item["pivot_index"]) for item in level["members"]),
                    0,
                ),
                "touch_count": len(hits),
                "touch_indices": hits,
                "reaction_magnitude_atr": max(reaction_moves, default=0.0),
                "penetration_depth_atr": penetration / latest_atr,
                "state": state,
                "member_count": len(level["members"]),
                "last_updated_time": latest_time,
                "events": level_events,
            }
        )

    return levels


def _manual_levels(
    manual_zones: Optional[Sequence[Any]],
    records: Sequence[Mapping[str, Any]],
    atr_values: Sequence[float],
    config: PriceActionConfig,
    calculated_at: Optional[int],
) -> List[Dict[str, Any]]:
    """Convert user-drawn zones into separately identified manual levels."""
    if manual_zones is None:
        return []
    if isinstance(manual_zones, (str, bytes)) or not isinstance(manual_zones, Sequence):
        raise PriceActionValidationError("manual_zones must be a sequence or None.")
    if not records:
        return []

    latest_close = float(records[-1]["close"])
    latest_atr = max(float(atr_values[-1]), 1e-12)
    latest_time = int(records[-1]["time"])
    levels: List[Dict[str, Any]] = []

    for index, zone in enumerate(manual_zones):
        zone_type = str(_get_value(zone, "zone_type", "")).strip().upper()
        if zone_type not in {"SUPPORT", "RESISTANCE"}:
            raise PriceActionValidationError(
                f"Manual zone at index {index} must have zone_type SUPPORT or RESISTANCE."
            )
        lower = _finite_float(_get_value(zone, "low"))
        upper = _finite_float(_get_value(zone, "high"))
        if lower is None or upper is None or lower > upper:
            raise PriceActionValidationError(
                f"Manual zone at index {index} has invalid low/high boundaries."
            )
        start_time = _finite_int(_get_value(zone, "start_time"))
        end_time = _finite_int(_get_value(zone, "end_time"))
        if calculated_at is not None:
            if start_time is not None and start_time > calculated_at:
                continue
            if end_time is not None and end_time <= calculated_at:
                continue

        active_indices = [
            item_index
            for item_index, item in enumerate(records)
            if start_time is None or int(item["time"]) >= start_time
        ]
        if not active_indices:
            continue
        active_records = [records[item_index] for item_index in active_indices]
        active_atr = [atr_values[item_index] for item_index in active_indices]
        center = (lower + upper) / 2.0
        source_type = "LOW" if zone_type == "SUPPORT" else "HIGH"
        hits: List[int] = []
        previous_touched = False
        last_episode_start: Optional[int] = None
        required_gap = config.touch_separation_bars or 1
        for active_index, candle in enumerate(active_records):
            touched = (
                float(candle["high"]) >= lower
                and float(candle["low"]) <= upper
            )
            if touched and not previous_touched:
                if last_episode_start is None or active_index - last_episode_start >= required_gap:
                    hits.append(active_index)
                    last_episode_start = active_index
            previous_touched = touched

        reactions: List[float] = []
        for hit_index in hits:
            later = active_records[hit_index + 1:]
            if not later:
                continue
            move = (
                max(float(item["high"]) for item in later) - center
                if source_type == "LOW"
                else center - min(float(item["low"]) for item in later)
            )
            reactions.append(max(move, 0.0) / latest_atr)

        penetration = max(
            max(upper - float(item["low"]), float(item["high"]) - lower, 0.0)
            for item in active_records
            if float(item["high"]) >= lower and float(item["low"]) <= upper
        ) if hits else 0.0
        level_seed = {
            "source": "manual",
            "source_type": source_type,
            "center": center,
            "lower": lower,
            "upper": upper,
        }
        level_events = _evaluate_single_level_events(
            active_records,
            level_seed,
            active_atr,
            config,
        )
        state = (
            "inside_zone" if lower <= latest_close <= upper
            else "active_support" if source_type == "LOW" and latest_close > upper
            else "active_resistance" if source_type == "HIGH" and latest_close < lower
            else "candidate"
        )
        if level_events.get("BROKEN_LEVEL") is True:
            state = "broken"
        if level_events.get("RETESTED_LEVEL") is True:
            state = "flipped_role_candidate"

        zone_id = _get_value(zone, "zone_id", _get_value(zone, "id"))
        levels.append(
            {
                "level_id": f"manual_{zone_id}" if zone_id is not None else f"manual_{index}",
                "source": "manual",
                "source_id": zone_id,
                "source_type": source_type,
                "center": center,
                "lower": lower,
                "upper": upper,
                "width": upper - lower,
                "width_atr": (upper - lower) / latest_atr,
                "distance_to_level_atr": (latest_close - center) / latest_atr,
                "level_age_bars": max(len(active_records) - 1, 0),
                "touch_count": len(hits),
                "touch_indices": hits,
                "reaction_magnitude_atr": max(reactions, default=0.0),
                "penetration_depth_atr": penetration / latest_atr,
                "state": state,
                "member_count": 1,
                "first_time": start_time if start_time is not None else int(active_records[0]["time"]),
                "last_time": end_time,
                "last_updated_time": latest_time,
                "events": level_events,
            }
        )

    return levels


def _level_events(
    records: Sequence[Mapping[str, Any]],
    levels: Sequence[Mapping[str, Any]],
    atr_values: Sequence[float],
    config: PriceActionConfig,
) -> Dict[str, Any]:
    if not records:
        return {name: None for name in PRICE_BEHAVIOR_EVENT_NAMES}

    aggregate: Dict[str, Optional[bool]] = {
        "APPROACH": None,
        "TOUCH": False if levels else None,
        "REJECTION": None,
        "BREAKTHROUGH": None,
        "FALSE_BREAKOUT": None,
        "CONSOLIDATION": None,
        "REVERSAL_CANDIDATE": None,
        "CONTINUATION_CANDIDATE": None,
    }
    for level in levels:
        level_events = level.get("events", {})
        if not isinstance(level_events, Mapping):
            continue
        for aggregate_name, level_name in (
            ("APPROACH", "APPROACH"),
            ("TOUCH", "TOUCH"),
            ("REJECTION", "REJECTION"),
            ("BREAKTHROUGH", "BROKEN_LEVEL"),
            ("FALSE_BREAKOUT", "FALSE_BREAKOUT"),
        ):
            value = level_events.get(level_name)
            if value is True:
                aggregate[aggregate_name] = True
            elif value is False and aggregate[aggregate_name] is None:
                aggregate[aggregate_name] = False

    return aggregate


# ============================================================================
# PRICE ACTION PATTERNS
# ============================================================================

def _pattern_record(
    pattern_id: str,
    present: Optional[bool],
    stage: str,
    direction_bias: Optional[float],
    start_index: Optional[int],
    end_index: Optional[int],
    records: Sequence[Mapping[str, Any]],
    atr: Optional[float],
    anchors: Optional[Mapping[str, float]] = None,
    measurements: Optional[Mapping[str, Any]] = None,
    invalidated: Optional[bool] = None,
) -> Dict[str, Any]:
    if start_index is None or end_index is None or not records:
        start_time = None
        age = None
    else:
        start_time = int(records[start_index]["time"])
        age = max(end_index - start_index, 0)

    scale = max(float(atr or 0.0), 1e-12)
    reference_close = (
        float(records[end_index]["close"])
        if records and end_index is not None
        else 0.0
    )
    normalized_anchors = {
        str(name): (float(value) - reference_close) / scale
        for name, value in (anchors or {}).items()
    }
    measurement_values = dict(measurements or {})
    boundary_distances = {
        str(name): float(value)
        for name, value in measurement_values.items()
        if "distance_atr" in str(name) and _finite_float(value) is not None
    }
    stage_code = PATTERN_STAGE_CODES[stage]
    return {
        "pattern_id": pattern_id,
        "candidate_presence": present,
        "development_stage": stage,
        "development_stage_code": stage_code,
        "directional_geometry_bias": direction_bias,
        "start_age_bars": age,
        "first_observed_timestamp": start_time,
        "last_updated_timestamp": int(records[end_index]["time"]) if records else None,
        "key_anchor_points_atr": normalized_anchors,
        "normalized_boundary_distances": boundary_distances,
        "measurements": measurement_values,
        "completion_status": stage == "completed_or_confirmed",
        "invalidation_status": bool(invalidated) if invalidated is not None else False,
        "data_confidence_or_validity_mask": present is not None,
    }


def _single_candle_patterns(
    records: Sequence[Mapping[str, Any]],
    candle_features: Sequence[Mapping[str, Optional[float]]],
    atr_values: Sequence[float],
    config: PriceActionConfig,
) -> List[Dict[str, Any]]:
    if not records:
        return []

    index = len(records) - 1
    feature = candle_features[index]
    body = max(float(feature["body_size_atr"] or 0.0), 1e-12)
    lower_wick_body = _safe_ratio(float(feature["lower_wick_atr"] or 0.0), body)
    upper_wick_body = _safe_ratio(float(feature["upper_wick_atr"] or 0.0), body)
    body_ratio = feature["body_ratio"]
    close_location = feature["close_location"]
    atr = max(float(atr_values[index]), 1e-12)
    patterns: List[Dict[str, Any]] = []

    hammer_parameters = (
        config.hammer_lower_wick_body_min,
        config.hammer_upper_wick_body_max,
        config.hammer_close_location_min,
        config.hammer_body_ratio_max,
    )
    hammer_evaluable = _pattern_thresholds_available(*hammer_parameters)
    hammer_present = None
    if hammer_evaluable:
        hammer_present = (
            lower_wick_body is not None
            and upper_wick_body is not None
            and body_ratio is not None
            and close_location is not None
            and lower_wick_body >= float(config.hammer_lower_wick_body_min)
            and upper_wick_body <= float(config.hammer_upper_wick_body_max)
            and close_location >= float(config.hammer_close_location_min)
            and body_ratio <= float(config.hammer_body_ratio_max)
        )
    patterns.append(
        _pattern_record(
            "HAMMER_CANDIDATE",
            hammer_present,
            "completed_or_confirmed" if hammer_present else "not_present",
            1.0 if hammer_present else None,
            index if hammer_present else None,
            index,
            records,
            atr,
            {"low": float(records[index]["low"]), "high": float(records[index]["high"])},
            {
                "lower_wick_body_ratio": lower_wick_body,
                "upper_wick_body_ratio": upper_wick_body,
                "body_ratio": body_ratio,
                "close_location": close_location,
            },
        )
    )

    shooting_parameters = (
        config.shooting_star_upper_wick_body_min,
        config.shooting_star_lower_wick_body_max,
        config.shooting_star_close_location_max,
        config.shooting_star_body_ratio_max,
    )
    shooting_evaluable = _pattern_thresholds_available(*shooting_parameters)
    shooting_present = None
    if shooting_evaluable:
        shooting_present = (
            lower_wick_body is not None
            and upper_wick_body is not None
            and body_ratio is not None
            and close_location is not None
            and upper_wick_body >= float(config.shooting_star_upper_wick_body_min)
            and lower_wick_body <= float(config.shooting_star_lower_wick_body_max)
            and close_location <= float(config.shooting_star_close_location_max)
            and body_ratio <= float(config.shooting_star_body_ratio_max)
        )
    patterns.append(
        _pattern_record(
            "SHOOTING_STAR_CANDIDATE",
            shooting_present,
            "completed_or_confirmed" if shooting_present else "not_present",
            -1.0 if shooting_present else None,
            index if shooting_present else None,
            index,
            records,
            atr,
            {"low": float(records[index]["low"]), "high": float(records[index]["high"])},
            {
                "upper_wick_body_ratio": upper_wick_body,
                "lower_wick_body_ratio": lower_wick_body,
                "body_ratio": body_ratio,
                "close_location": close_location,
            },
        )
    )

    pin_parameters = (
        config.pin_bar_dominant_wick_body_min,
        config.pin_bar_opposite_wick_body_max,
        config.pin_bar_close_location_min,
        config.pin_bar_close_location_max,
    )
    pin_evaluable = _pattern_thresholds_available(*pin_parameters)
    pin_present: Optional[bool] = None
    pin_bias: Optional[float] = None
    if pin_evaluable:
        bullish_pin = (
            lower_wick_body is not None
            and upper_wick_body is not None
            and close_location is not None
            and lower_wick_body >= float(config.pin_bar_dominant_wick_body_min)
            and upper_wick_body <= float(config.pin_bar_opposite_wick_body_max)
            and close_location >= float(config.pin_bar_close_location_min)
        )
        bearish_pin = (
            lower_wick_body is not None
            and upper_wick_body is not None
            and close_location is not None
            and upper_wick_body >= float(config.pin_bar_dominant_wick_body_min)
            and lower_wick_body <= float(config.pin_bar_opposite_wick_body_max)
            and close_location <= float(config.pin_bar_close_location_max)
        )
        pin_present = bool(bullish_pin or bearish_pin)
        if bullish_pin:
            pin_bias = 1.0
        elif bearish_pin:
            pin_bias = -1.0
    patterns.append(
        _pattern_record(
            "PIN_BAR_CANDIDATE",
            pin_present,
            "completed_or_confirmed" if pin_present else "not_present",
            pin_bias,
            index if pin_present else None,
            index,
            records,
            atr,
            {"low": float(records[index]["low"]), "high": float(records[index]["high"])},
            {
                "upper_wick_body_ratio": upper_wick_body,
                "lower_wick_body_ratio": lower_wick_body,
                "body_ratio": body_ratio,
                "close_location": close_location,
            },
        )
    )

    return patterns


def _engulfing_patterns(
    records: Sequence[Mapping[str, Any]],
    atr: float,
) -> List[Dict[str, Any]]:
    if len(records) < 2:
        return [
            _pattern_record(name, None, "not_present", None, None, None, records, atr)
            for name in ("BULLISH_ENGULFING_CANDIDATE", "BEARISH_ENGULFING_CANDIDATE")
        ]

    previous = records[-2]
    current = records[-1]
    previous_open = float(previous["open"])
    previous_close = float(previous["close"])
    current_open = float(current["open"])
    current_close = float(current["close"])
    previous_bearish = previous_close < previous_open
    previous_bullish = previous_close > previous_open
    current_bullish = current_close > current_open
    current_bearish = current_close < current_open

    bullish = (
        previous_bearish
        and current_bullish
        and min(current_open, current_close) <= min(previous_open, previous_close)
        and max(current_open, current_close) >= max(previous_open, previous_close)
    )
    bearish = (
        previous_bullish
        and current_bearish
        and min(current_open, current_close) <= min(previous_open, previous_close)
        and max(current_open, current_close) >= max(previous_open, previous_close)
    )
    return [
        _pattern_record(
            "BULLISH_ENGULFING_CANDIDATE",
            bullish,
            "completed_or_confirmed" if bullish else "not_present",
            1.0 if bullish else None,
            len(records) - 2 if bullish else None,
            len(records) - 1,
            records,
            atr,
            {"previous_body_low": min(previous_open, previous_close), "current_body_high": max(current_open, current_close)},
        ),
        _pattern_record(
            "BEARISH_ENGULFING_CANDIDATE",
            bearish,
            "completed_or_confirmed" if bearish else "not_present",
            -1.0 if bearish else None,
            len(records) - 2 if bearish else None,
            len(records) - 1,
            records,
            atr,
            {"previous_body_high": max(previous_open, previous_close), "current_body_low": min(current_open, current_close)},
        ),
    ]


def _last_swings_by_type(
    swings: Sequence[Mapping[str, Any]],
    pivot_type: str,
    count: int,
) -> List[Mapping[str, Any]]:
    return [item for item in swings if item["pivot_type"] == pivot_type][-count:]


def _multi_swing_patterns(
    records: Sequence[Mapping[str, Any]],
    pivots: Sequence[Mapping[str, Any]],
    swings: Sequence[Mapping[str, Any]],
    atr_values: Sequence[float],
    config: PriceActionConfig,
) -> List[Dict[str, Any]]:
    if not records:
        return []
    current_index = len(records) - 1
    current_atr = max(float(atr_values[-1]), 1e-12)
    current_close = float(records[-1]["close"])
    atr_ready = len(records) >= config.atr_period
    patterns: List[Dict[str, Any]] = []

    # Double Top
    top_present: Optional[bool] = None
    top_stage = "not_present"
    top_start: Optional[int] = None
    top_measurements: Dict[str, Any] = {}
    recent_highs = _last_swings_by_type(swings, "HIGH", 2)
    recent_lows = _last_swings_by_type(swings, "LOW", 1)
    if atr_ready and config.double_top_similarity_tolerance_atr is not None and len(recent_highs) == 2:
        first_high, second_high = recent_highs
        intermediate_lows = [
            item for item in swings
            if item["pivot_type"] == "LOW"
            and int(first_high["pivot_index"]) < int(item["pivot_index"]) < int(second_high["pivot_index"])
        ]
        bars_between = int(second_high["pivot_index"]) - int(first_high["pivot_index"])
        similarity = abs(float(second_high["price"]) - float(first_high["price"])) / current_atr
        bars_valid = (
            (config.double_pattern_min_bars is None or bars_between >= config.double_pattern_min_bars)
            and (config.double_pattern_max_bars is None or bars_between <= config.double_pattern_max_bars)
        )
        top_present = (
            similarity <= config.double_top_similarity_tolerance_atr
            and bars_valid
            and bool(intermediate_lows)
        )
        if top_present:
            trough = intermediate_lows[-1]
            neckline = float(trough["price"])
            top_start = int(first_high["pivot_index"])
            top_stage = "developing"
            if config.breakout_buffer_atr is not None and current_close < neckline - config.breakout_buffer_atr * current_atr:
                top_stage = "completed_or_confirmed"
            elif current_close > max(float(first_high["price"]), float(second_high["price"])) + (config.breakout_buffer_atr or 0.0) * current_atr:
                top_stage = "invalidated"
            top_measurements = {
                "peak_similarity_atr": similarity,
                "bars_between_peaks": bars_between,
                "neckline_distance_atr": (current_close - neckline) / current_atr,
            }
    patterns.append(
        _pattern_record(
            "DOUBLE_TOP_CANDIDATE",
            top_present,
            top_stage,
            -1.0 if top_present else None,
            top_start,
            current_index,
            records,
            current_atr,
            {"peak_1": float(recent_highs[-2]["price"]), "peak_2": float(recent_highs[-1]["price"])} if top_present else None,
            top_measurements,
            top_stage == "invalidated",
        )
    )

    # Double Bottom
    bottom_present: Optional[bool] = None
    bottom_stage = "not_present"
    bottom_start: Optional[int] = None
    bottom_measurements: Dict[str, Any] = {}
    recent_lows = _last_swings_by_type(swings, "LOW", 2)
    recent_highs = _last_swings_by_type(swings, "HIGH", 1)
    if atr_ready and config.double_bottom_similarity_tolerance_atr is not None and len(recent_lows) == 2:
        first_low, second_low = recent_lows
        intermediate_highs = [
            item for item in swings
            if item["pivot_type"] == "HIGH"
            and int(first_low["pivot_index"]) < int(item["pivot_index"]) < int(second_low["pivot_index"])
        ]
        bars_between = int(second_low["pivot_index"]) - int(first_low["pivot_index"])
        similarity = abs(float(second_low["price"]) - float(first_low["price"])) / current_atr
        bars_valid = (
            (config.double_pattern_min_bars is None or bars_between >= config.double_pattern_min_bars)
            and (config.double_pattern_max_bars is None or bars_between <= config.double_pattern_max_bars)
        )
        bottom_present = (
            similarity <= config.double_bottom_similarity_tolerance_atr
            and bars_valid
            and bool(intermediate_highs)
        )
        if bottom_present:
            peak = intermediate_highs[-1]
            neckline = float(peak["price"])
            bottom_start = int(first_low["pivot_index"])
            bottom_stage = "developing"
            if config.breakout_buffer_atr is not None and current_close > neckline + config.breakout_buffer_atr * current_atr:
                bottom_stage = "completed_or_confirmed"
            elif current_close < min(float(first_low["price"]), float(second_low["price"])) - (config.breakout_buffer_atr or 0.0) * current_atr:
                bottom_stage = "invalidated"
            bottom_measurements = {
                "trough_similarity_atr": similarity,
                "bars_between_troughs": bars_between,
                "neckline_distance_atr": (current_close - neckline) / current_atr,
            }
    patterns.append(
        _pattern_record(
            "DOUBLE_BOTTOM_CANDIDATE",
            bottom_present,
            bottom_stage,
            1.0 if bottom_present else None,
            bottom_start,
            current_index,
            records,
            current_atr,
            {"trough_1": float(recent_lows[-2]["price"]), "trough_2": float(recent_lows[-1]["price"])} if bottom_present else None,
            bottom_measurements,
            bottom_stage == "invalidated",
        )
    )

    # Head and Shoulders and its inverse use five alternating confirmed swings.
    def shoulder_pattern(inverse: bool) -> Dict[str, Any]:
        expected = ("LOW", "HIGH", "LOW", "HIGH", "LOW") if inverse else ("HIGH", "LOW", "HIGH", "LOW", "HIGH")
        if len(swings) < 5:
            return _pattern_record(
                "INVERSE_HEAD_AND_SHOULDERS_CANDIDATE" if inverse else "HEAD_AND_SHOULDERS_CANDIDATE",
                None,
                "not_present",
                None,
                None,
                current_index,
                records,
                current_atr,
            )
        last_five = list(swings[-5:])
        if tuple(item["pivot_type"] for item in last_five) != expected:
            return _pattern_record(
                "INVERSE_HEAD_AND_SHOULDERS_CANDIDATE" if inverse else "HEAD_AND_SHOULDERS_CANDIDATE",
                False,
                "not_present",
                None,
                None,
                current_index,
                records,
                current_atr,
            )

        first_shoulder = float(last_five[0]["price"])
        first_neckline = float(last_five[1]["price"])
        head = float(last_five[2]["price"])
        second_neckline = float(last_five[3]["price"])
        second_shoulder = float(last_five[4]["price"])
        shoulder_similarity = abs(first_shoulder - second_shoulder) / current_atr
        head_height = (
            min(first_shoulder, second_shoulder) - head
            if inverse
            else head - max(first_shoulder, second_shoulder)
        ) / current_atr
        evaluable = (
            atr_ready
            and config.head_min_height_atr is not None
            and config.shoulder_similarity_tolerance_atr is not None
        )
        present = None if not evaluable else (
            head_height >= config.head_min_height_atr
            and shoulder_similarity <= config.shoulder_similarity_tolerance_atr
        )
        stage = "developing" if present else "not_present"
        neckline_left_index = int(last_five[1]["pivot_index"])
        neckline_right_index = int(last_five[3]["pivot_index"])
        neckline = first_neckline
        if neckline_right_index != neckline_left_index:
            neckline_slope = (second_neckline - first_neckline) / (
                neckline_right_index - neckline_left_index
            )
            neckline = first_neckline + neckline_slope * (
                current_index - neckline_left_index
            )
        if present:
            if config.breakout_buffer_atr is not None:
                confirmed = (
                    current_close > neckline + config.breakout_buffer_atr * current_atr
                    if inverse
                    else current_close < neckline - config.breakout_buffer_atr * current_atr
                )
                invalidated = (
                    current_close < head - config.breakout_buffer_atr * current_atr
                    if inverse
                    else current_close > head + config.breakout_buffer_atr * current_atr
                )
                if confirmed:
                    stage = "completed_or_confirmed"
                elif invalidated:
                    stage = "invalidated"
        return _pattern_record(
            "INVERSE_HEAD_AND_SHOULDERS_CANDIDATE" if inverse else "HEAD_AND_SHOULDERS_CANDIDATE",
            present,
            stage,
            1.0 if inverse and present else -1.0 if present else None,
            int(last_five[0]["pivot_index"]) if present else None,
            current_index,
            records,
            current_atr,
            {
                "left_shoulder": first_shoulder,
                "head": head,
                "right_shoulder": second_shoulder,
                "neckline_left": first_neckline,
                "neckline_right": second_neckline,
            } if present else None,
            {
                "head_height_atr": head_height,
                "shoulder_similarity_atr": shoulder_similarity,
                "neckline_distance_atr": (current_close - neckline) / current_atr,
            },
            stage == "invalidated",
        )

    patterns.append(shoulder_pattern(False))
    patterns.append(shoulder_pattern(True))

    # Triangles and wedges are measured from the latest confirmed swing boundaries.
    highs = _last_swings_by_type(swings, "HIGH", 3)
    lows = _last_swings_by_type(swings, "LOW", 3)
    triangle_present: Optional[bool] = None
    wedge_present: Optional[bool] = None
    triangle_stage = "not_present"
    wedge_stage = "not_present"
    triangle_measurements: Dict[str, Any] = {}
    wedge_measurements: Dict[str, Any] = {}
    if len(highs) >= 2 and len(lows) >= 2:
        high_indices = [float(item["pivot_index"]) for item in highs]
        low_indices = [float(item["pivot_index"]) for item in lows]
        high_prices = [float(item["price"]) for item in highs]
        low_prices = [float(item["price"]) for item in lows]
        upper_line_slope, upper_intercept = _regression_line(high_indices, high_prices)
        lower_line_slope, lower_intercept = _regression_line(low_indices, low_prices)
        upper_slope = upper_line_slope / current_atr if upper_line_slope is not None else None
        lower_slope = lower_line_slope / current_atr if lower_line_slope is not None else None
        if (
            upper_line_slope is not None
            and lower_line_slope is not None
            and upper_intercept is not None
            and lower_intercept is not None
        ):
            start_index = float(max(high_indices[0], low_indices[0]))
            end_index = float(min(high_indices[-1], low_indices[-1]))
            if end_index > start_index:
                start_width = (
                    upper_intercept + upper_line_slope * start_index
                    - lower_intercept - lower_line_slope * start_index
                )
                end_width = (
                    upper_intercept + upper_line_slope * end_index
                    - lower_intercept - lower_line_slope * end_index
                )
                contraction = _safe_ratio(end_width, start_width)
            else:
                start_width = end_width = contraction = None
        else:
            start_width = end_width = contraction = None
        if upper_slope is not None and lower_slope is not None and contraction is not None:
            triangle_present = upper_slope < lower_slope and end_width > 0.0 and end_width < start_width
            wedge_present = (
                upper_slope > lower_slope
                and end_width > 0.0
                and end_width < start_width
                and (upper_slope > 0.0 and lower_slope > 0.0
                     or upper_slope < 0.0 and lower_slope < 0.0)
            )
            triangle_stage = "developing" if triangle_present else "not_present"
            wedge_stage = "developing" if wedge_present else "not_present"
            if config.breakout_buffer_atr is not None:
                latest_upper = max(high_prices[-2:])
                latest_lower = min(low_prices[-2:])
                buffer = config.breakout_buffer_atr * current_atr
                if current_close > latest_upper + buffer or current_close < latest_lower - buffer:
                    if triangle_present:
                        triangle_stage = "completed_or_confirmed"
                    if wedge_present:
                        wedge_stage = "completed_or_confirmed"
            triangle_measurements = {
                "upper_boundary_slope": upper_slope,
                "lower_boundary_slope": lower_slope,
                "width_start_atr": start_width / current_atr,
                "width_now_atr": end_width / current_atr,
                "width_contraction_ratio": contraction,
            }
            wedge_measurements = dict(triangle_measurements)

    patterns.append(
        _pattern_record(
            "TRIANGLE_CANDIDATE",
            triangle_present,
            triangle_stage,
            0.0 if triangle_present else None,
            min(int(item["pivot_index"]) for item in highs + lows) if triangle_present else None,
            current_index,
            records,
            current_atr,
            measurements=triangle_measurements,
        )
    )
    patterns.append(
        _pattern_record(
            "WEDGE_CANDIDATE",
            wedge_present,
            wedge_stage,
            -1.0 if wedge_present and triangle_measurements.get("upper_boundary_slope", 0.0) > 0.0 else 1.0 if wedge_present else None,
            min(int(item["pivot_index"]) for item in highs + lows) if wedge_present else None,
            current_index,
            records,
            current_atr,
            measurements=wedge_measurements,
        )
    )

    # A flag needs an impulse and a following consolidation. Its thresholds are
    # intentionally configurable because the theory document leaves them open.
    flag_present: Optional[bool] = None
    flag_measurements: Dict[str, Any] = {}
    if (
        atr_ready
        and config.flag_impulse_min_move_atr is not None
        and config.flag_max_retracement_ratio is not None
        and len(swings) >= 2
    ):
        first = swings[-2]
        second = swings[-1]
        impulse_atr = abs(float(second["price"]) - float(first["price"])) / current_atr
        impulse_direction = 1.0 if float(second["price"]) > float(first["price"]) else -1.0
        following = records[int(second["pivot_index"]) + 1:]
        if following:
            retracement = (
                max(float(second["price"]) - min(float(item["low"]) for item in following), 0.0)
                if impulse_direction > 0.0
                else max(max(float(item["high"]) for item in following) - float(second["price"]), 0.0)
            ) / max(abs(float(second["price"]) - float(first["price"])), 1e-12)
            flag_present = (
                impulse_atr >= config.flag_impulse_min_move_atr
                and retracement <= config.flag_max_retracement_ratio
            )
            flag_measurements = {
                "impulse_move_atr": impulse_atr,
                "retracement_ratio": retracement,
                "consolidation_duration_bars": len(following),
                "channel_slope_atr": (
                    _linear_slope([float(item["close"]) for item in following]) / current_atr
                    if _linear_slope([float(item["close"]) for item in following]) is not None
                    else None
                ),
                "channel_width_atr": (
                    max(float(item["high"]) for item in following)
                    - min(float(item["low"]) for item in following)
                ) / current_atr,
            }
            flag_stage = "developing" if flag_present else "not_present"
            if flag_present and config.breakout_buffer_atr is not None and len(following) >= 2:
                consolidation_before_current = following[:-1]
                buffer = config.breakout_buffer_atr * current_atr
                if impulse_direction > 0.0:
                    boundary = max(float(item["high"]) for item in consolidation_before_current)
                    if current_close > boundary + buffer:
                        flag_stage = "completed_or_confirmed"
                else:
                    boundary = min(float(item["low"]) for item in consolidation_before_current)
                    if current_close < boundary - buffer:
                        flag_stage = "completed_or_confirmed"
    else:
        flag_stage = "not_present"
    patterns.append(
        _pattern_record(
            "FLAG_CANDIDATE",
            flag_present,
            flag_stage,
            (1.0 if swings[-1]["price"] > swings[-2]["price"] else -1.0) if flag_present and len(swings) >= 2 else None,
            int(swings[-2]["pivot_index"]) if flag_present and len(swings) >= 2 else None,
            current_index,
            records,
            current_atr,
            measurements=flag_measurements,
        )
    )

    return patterns


# ============================================================================
# PRICE BEHAVIOR AND MARKET CONTEXT
# ============================================================================

def _price_behavior(
    records: Sequence[Mapping[str, Any]],
    atr_values: Sequence[float],
    events: Mapping[str, Optional[bool]],
    market_structure: Mapping[str, Any],
    config: PriceActionConfig,
) -> Dict[str, Any]:
    if not records:
        return {"events": dict(events), "measurements": {}}

    latest = records[-1]
    atr = max(float(atr_values[-1]), 1e-12)
    window = config.consolidation_window
    consolidation_metrics: Dict[str, Optional[float]] = {
        "window_range_atr": None,
        "rolling_atr_ratio": None,
        "regression_slope_atr": None,
        "boundary_width_atr": None,
    }
    consolidation: Optional[bool] = None
    if window is not None and len(records) >= window:
        selected = records[-window:]
        high = max(float(item["high"]) for item in selected)
        low = min(float(item["low"]) for item in selected)
        close_values = [float(item["close"]) for item in selected]
        range_atr = (high - low) / atr
        slope = _linear_slope(close_values)
        slope_atr = slope / atr if slope is not None else None
        short_atr = float(np.mean(np.asarray(atr_values[-window:], dtype=np.float64)))
        long_length = config.long_context_length or len(atr_values)
        long_values = atr_values[-long_length:]
        long_atr = float(np.mean(np.asarray(long_values, dtype=np.float64)))
        atr_ratio = short_atr / max(long_atr, 1e-12)
        consolidation_metrics = {
            "window_range_atr": range_atr,
            "rolling_atr_ratio": atr_ratio,
            "regression_slope_atr": slope_atr,
            "boundary_width_atr": range_atr,
        }
        if (
            config.consolidation_atr_ratio_max is not None
            and config.consolidation_slope_max_atr is not None
            and slope_atr is not None
        ):
            consolidation = (
                atr_ratio <= config.consolidation_atr_ratio_max
                and abs(slope_atr) <= config.consolidation_slope_max_atr
            )

    behavior_events = dict(events)
    behavior_events["CONSOLIDATION"] = consolidation
    uptrend = market_structure.get("uptrend_candidate")
    downtrend = market_structure.get("downtrend_candidate")
    behavior_events["REVERSAL_CANDIDATE"] = (
        bool((uptrend and market_structure.get("lower_low")) or (downtrend and market_structure.get("higher_high")))
        if uptrend is not None and downtrend is not None
        else None
    )
    behavior_events["CONTINUATION_CANDIDATE"] = (
        bool(uptrend or downtrend)
        if uptrend is not None and downtrend is not None
        else None
    )

    momentum: Optional[float] = None
    if config.momentum_window is not None and len(records) > config.momentum_window:
        start = float(records[-config.momentum_window - 1]["close"])
        momentum = (float(latest["close"]) - start) / atr

    returns: List[float] = []
    for index in range(1, len(records)):
        previous_close = float(records[index - 1]["close"])
        current_close = float(records[index]["close"])
        if abs(previous_close) > 1e-12:
            returns.append((current_close - previous_close) / abs(previous_close))
    trend_strength: Optional[float] = None
    if returns:
        directional_move = abs(sum(returns))
        total_move = sum(abs(value) for value in returns)
        trend_strength = _safe_ratio(directional_move, total_move)

    return {
        "events": behavior_events,
        "measurements": {
            **consolidation_metrics,
            "momentum_atr": momentum,
            "trend_strength": trend_strength,
        },
    }


def _market_context(
    records: Sequence[Mapping[str, Any]],
    atr_values: Sequence[float],
    levels: Sequence[Mapping[str, Any]],
    market_structure: Mapping[str, Any],
    timeframe: str,
    config: PriceActionConfig,
) -> Dict[str, Any]:
    if not records:
        return {}

    latest = records[-1]
    current_atr = max(float(atr_values[-1]), 1e-12)
    long_atr_values = atr_values
    volatility_ratio = None
    if len(long_atr_values) >= config.atr_period:
        reference_values = long_atr_values
        if config.long_context_length is not None:
            reference_values = long_atr_values[-config.long_context_length:]
        if len(reference_values) >= 2:
            reference = float(np.median(np.asarray(reference_values, dtype=np.float64)))
            volatility_ratio = current_atr / max(reference, 1e-12)

    nearest_support = None
    nearest_resistance = None
    support_levels = [
        item for item in levels
        if item["source_type"] == "LOW" and float(item["center"]) <= float(latest["close"])
    ]
    resistance_levels = [
        item for item in levels
        if item["source_type"] == "HIGH" and float(item["center"]) >= float(latest["close"])
    ]
    if support_levels:
        nearest_support = max(support_levels, key=lambda item: float(item["center"]))
    if resistance_levels:
        nearest_resistance = min(resistance_levels, key=lambda item: float(item["center"]))

    volume_context: Dict[str, Optional[float]] = {
        "volume_ratio": None,
        "tick_volume_ratio": None,
        "spread_atr": None,
    }
    reference_window = config.volume_reference_window
    if reference_window is not None:
        for source_name, result_name in (
            ("volume", "volume_ratio"),
            ("tick_volume", "tick_volume_ratio"),
        ):
            values = [
                float(item[source_name])
                for item in records[-reference_window:]
                if item.get(source_name) is not None
            ]
            current_value = latest.get(source_name)
            if current_value is not None and len(values) >= 2:
                reference = float(np.median(np.asarray(values[:-1], dtype=np.float64)))
                volume_context[result_name] = _safe_ratio(float(current_value), reference)
    if latest.get("spread") is not None:
        volume_context["spread_atr"] = float(latest["spread"]) / current_atr

    session_context: Dict[str, Optional[float]] = {
        "session_hour_sin": None,
        "session_hour_cos": None,
        "session_id": None,
    }
    if config.session_timezone is not None:
        local_time = datetime.fromtimestamp(
            int(latest["time"]) + TIMEFRAME_SECONDS[timeframe],
            tz=timezone.utc,
        ).astimezone(ZoneInfo(config.session_timezone))
        hour_fraction = local_time.hour + local_time.minute / 60.0
        angle = 2.0 * math.pi * hour_fraction / 24.0
        session_context["session_hour_sin"] = math.sin(angle)
        session_context["session_hour_cos"] = math.cos(angle)
        if config.session_windows is not None:
            for name, hours in config.session_windows.items():
                start_hour, end_hour = int(hours[0]), int(hours[1])
                if start_hour <= end_hour:
                    active = start_hour <= local_time.hour < end_hour
                else:
                    active = local_time.hour >= start_hour or local_time.hour < end_hour
                if active:
                    session_context["session_id"] = str(name)
                    break

    return {
        "volatility": {
            "atr": current_atr,
            "atr_to_history_median": volatility_ratio,
        },
        "momentum": {
            "momentum_atr": None,
        },
        "trend": {
            "uptrend_candidate": market_structure.get("uptrend_candidate"),
            "downtrend_candidate": market_structure.get("downtrend_candidate"),
            "trend_strength": None,
        },
        "relative_price_distance": {
            "nearest_support_distance_atr": (
                float(nearest_support["distance_to_level_atr"])
                if nearest_support is not None else None
            ),
            "nearest_resistance_distance_atr": (
                float(nearest_resistance["distance_to_level_atr"])
                if nearest_resistance is not None else None
            ),
        },
        "nearest_levels": {
            "support": dict(nearest_support) if nearest_support is not None else None,
            "resistance": dict(nearest_resistance) if nearest_resistance is not None else None,
        },
        "volume_context": volume_context,
        "trading_session": session_context,
    }


# ============================================================================
# PATTERN DEVELOPMENT
# ============================================================================

def _pattern_development(patterns: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    instances: List[Dict[str, Any]] = []
    for pattern in patterns:
        if pattern.get("candidate_presence") is not True:
            continue
        instances.append(
            {
                "pattern_instance_id": (
                    f"{pattern['pattern_id']}:{pattern.get('first_observed_timestamp')}"
                ),
                "pattern_type_id": pattern["pattern_id"],
                "first_observed_timestamp": pattern.get("first_observed_timestamp"),
                "last_updated_timestamp": pattern.get("last_updated_timestamp"),
                "anchor_points": dict(pattern.get("key_anchor_points_atr", {})),
                "current_stage": pattern.get("development_stage"),
                "age_in_bars": pattern.get("start_age_bars"),
                "normalized_geometry": dict(pattern.get("measurements", {})),
                "distance_to_completion_boundary": dict(pattern.get("normalized_boundary_distances", {})),
                "completion_condition_status": pattern.get("completion_status"),
                "invalidation_condition_status": pattern.get("invalidation_status"),
                "validity_mask": bool(pattern.get("data_confidence_or_validity_mask")),
            }
        )
    return {
        "instances": instances,
        "lifecycle_stage_codes": dict(PATTERN_STAGE_CODES),
    }


# ============================================================================
# ROLLING MEMORY
# ============================================================================

def _rolling_memory(
    records: Sequence[Mapping[str, Any]],
    candle_features: Sequence[Mapping[str, Optional[float]]],
    candle_types: Sequence[Mapping[str, Optional[bool]]],
    pivots: Sequence[Mapping[str, Any]],
    timeframe: str,
    config: PriceActionConfig,
) -> Dict[str, Any]:
    def select(length: Optional[int]) -> List[Dict[str, Any]]:
        if length is None:
            return []
        start = max(0, len(records) - length)
        return [
            {
                "time": int(records[index]["time"]),
                "features": dict(candle_features[index]),
                "validity_mask": {
                    name: (
                        value is not None
                        and (
                            bool(candle_features[index].get("atr_warmup_complete"))
                            or name not in {
                                "candle_range_atr",
                                "body_size_atr",
                                "upper_wick_atr",
                                "lower_wick_atr",
                                "gap_from_previous_close_atr",
                            }
                        )
                    )
                    for name, value in candle_features[index].items()
                },
            }
            for index in range(start, len(records))
        ]

    pivot_events: Dict[int, List[Dict[str, Any]]] = {}
    for pivot in pivots:
        recognition_time = int(pivot["recognition_time"])
        pivot_events.setdefault(recognition_time, []).append(
            {
                "pivot_type": pivot["pivot_type"],
                "pivot_time": int(pivot["pivot_time"]),
                "price": float(pivot["price"]),
                "confirmed": True,
            }
        )

    return {
        "candle_sequence": [
            {
                "time": int(records[index]["time"]),
                "features": dict(candle_features[index]),
                "validity_mask": {
                    name: (
                        value is not None
                        and (
                            bool(candle_features[index].get("atr_warmup_complete"))
                            or name not in {
                                "candle_range_atr",
                                "body_size_atr",
                                "upper_wick_atr",
                                "lower_wick_atr",
                                "gap_from_previous_close_atr",
                            }
                        )
                    )
                    for name, value in candle_features[index].items()
                },
            }
            for index in range(len(records))
        ],
        "context_sequence": [
            {
                "time": int(records[index]["time"]) + TIMEFRAME_SECONDS[timeframe],
                "candle_types": dict(candle_types[index]),
                "confirmed_pivot_events": pivot_events.get(
                    int(records[index]["time"]) + TIMEFRAME_SECONDS[timeframe], []
                ),
            }
            for index in range(len(records))
        ],
        "context_scales": {
            "short": select(config.short_context_length),
            "medium": select(config.medium_context_length),
            "long": select(config.long_context_length),
        },
        "valid_sequence_mask": [True] * len(records),
    }


# ============================================================================
# NUMERIC OUTPUT CONTRACT
# ============================================================================

def _latest_pattern_map(patterns: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    return {str(item["pattern_id"]): item for item in patterns}


def _feature_values(
    records: Sequence[Mapping[str, Any]],
    candle_features: Sequence[Mapping[str, Optional[float]]],
    candle_types: Sequence[Mapping[str, Optional[bool]]],
    market_structure: Mapping[str, Any],
    levels: Sequence[Mapping[str, Any]],
    patterns: Sequence[Mapping[str, Any]],
    events: Mapping[str, Optional[bool]],
    behavior: Mapping[str, Any],
    market_context: Mapping[str, Any],
    config: PriceActionConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    values: Dict[str, Optional[float]] = {name: None for name in PRICE_ACTION_FEATURE_NAMES}
    atr_ready = bool(candle_features[-1].get("atr_warmup_complete")) if records else False
    if records:
        for name, value in candle_features[-1].items():
            if name in CANDLE_FEATURE_NAMES:
                values[name] = value
        values["atr_warmup_complete"] = float(atr_ready)
        if not atr_ready:
            for name in (
                "candle_range_atr",
                "body_size_atr",
                "upper_wick_atr",
                "lower_wick_atr",
                "gap_from_previous_close_atr",
            ):
                values[name] = None
        for name, value in candle_types[-1].items():
            values[f"type_{name.lower()}"] = None if value is None else float(bool(value))

    for field_name in (
        "higher_high",
        "lower_high",
        "higher_low",
        "lower_low",
    ):
        result = market_structure.get(field_name)
        values[f"market_{field_name}"] = None if result is None else float(bool(result))

    for field_name in ("uptrend_candidate", "downtrend_candidate", "range_candidate"):
        result = market_structure.get(field_name)
        values[f"market_{field_name}"] = None if result is None else float(bool(result))

    nearest = market_context.get("nearest_levels", {}) if market_context else {}
    support = nearest.get("support") if isinstance(nearest, Mapping) else None
    resistance = nearest.get("resistance") if isinstance(nearest, Mapping) else None
    if support is not None:
        values["nearest_support_distance_atr"] = support.get("distance_to_level_atr")
        values["nearest_support_width_atr"] = support.get("width_atr")
        values["nearest_support_touch_count"] = float(support.get("touch_count", 0))
        values["nearest_support_is_manual"] = float(support.get("source") == "manual")
    if resistance is not None:
        values["nearest_resistance_distance_atr"] = resistance.get("distance_to_level_atr")
        values["nearest_resistance_width_atr"] = resistance.get("width_atr")
        values["nearest_resistance_touch_count"] = float(resistance.get("touch_count", 0))
        values["nearest_resistance_is_manual"] = float(resistance.get("source") == "manual")

    volatility = market_context.get("volatility", {}) if market_context else {}
    values["volatility_ratio"] = volatility.get("atr_to_history_median") if isinstance(volatility, Mapping) else None
    behavior_measurements = behavior.get("measurements", {}) if behavior else {}
    for source_name, target_name in (
        ("momentum_atr", "momentum_atr"),
        ("trend_strength", "trend_strength"),
        ("window_range_atr", "consolidation_range_atr"),
        ("rolling_atr_ratio", "consolidation_atr_ratio"),
    ):
        values[target_name] = behavior_measurements.get(source_name) if isinstance(behavior_measurements, Mapping) else None

    session = market_context.get("trading_session", {}) if market_context else {}
    if isinstance(session, Mapping):
        values["session_hour_sin"] = session.get("session_hour_sin")
        values["session_hour_cos"] = session.get("session_hour_cos")
    volume_context = market_context.get("volume_context", {}) if market_context else {}
    if isinstance(volume_context, Mapping):
        values["volume_ratio"] = volume_context.get("volume_ratio")
        values["tick_volume_ratio"] = volume_context.get("tick_volume_ratio")
        values["spread_atr"] = volume_context.get("spread_atr")

    if records and not atr_ready:
        for name in (
            "nearest_support_distance_atr",
            "nearest_resistance_distance_atr",
            "nearest_support_width_atr",
            "nearest_resistance_width_atr",
            "volatility_ratio",
            "momentum_atr",
            "consolidation_range_atr",
            "consolidation_atr_ratio",
            "spread_atr",
        ):
            values[name] = None

    pattern_map = _latest_pattern_map(patterns)
    for pattern_name in PATTERN_NAMES:
        pattern = pattern_map.get(pattern_name)
        presence = pattern.get("candidate_presence") if pattern is not None else None
        values[f"pattern_{pattern_name.lower()}_presence"] = (
            None if presence is None else float(bool(presence))
        )
    for event_name in PRICE_BEHAVIOR_EVENT_NAMES:
        event = events.get(event_name)
        values[f"event_{event_name.lower()}"] = None if event is None else float(bool(event))

    vector = np.zeros(len(PRICE_ACTION_FEATURE_NAMES), dtype=np.float32)
    mask = np.zeros(len(PRICE_ACTION_FEATURE_NAMES), dtype=np.float32)
    for index, name in enumerate(PRICE_ACTION_FEATURE_NAMES):
        value, valid = _value_and_mask(values.get(name))
        vector[index] = value
        mask[index] = valid
    return vector, mask


def build_price_action_feature_row(
    candles: Sequence[Any],
    *,
    timeframe: str,
    calculated_at: Optional[int] = None,
    config: Optional[PriceActionConfig | Mapping[str, Any]] = None,
    manual_zones: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Return the fixed-width numerical Price Action row and validity mask."""
    result = analyze_price_action(
        candles,
        timeframe=timeframe,
        calculated_at=calculated_at,
        config=config,
        manual_zones=manual_zones,
    )
    return {
        "feature_names": list(PRICE_ACTION_FEATURE_NAMES),
        "features": result["feature_vector"],
        "validity_mask": result["feature_mask"],
        "metadata": {
            "version": result["version"],
            "schema_version": result["schema_version"],
            "timeframe": result["timeframe"],
            "calculated_at": result["calculated_at"],
            "candle_count": result["candle_count"],
        },
    }


# ============================================================================
# MAIN PRICE ACTION ANALYSIS
# ============================================================================

def analyze_price_action(
    candles: Sequence[Any],
    *,
    timeframe: str,
    calculated_at: Optional[int] = None,
    config: Optional[PriceActionConfig | Mapping[str, Any]] = None,
    manual_zones: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Analyze one timeframe using only candles closed by ``calculated_at``.

    The returned structures describe market observations. They are not trade
    instructions. A missing threshold produces an unavailable (None) detector
    result, with a corresponding zero in the feature validity mask.
    """
    normalized_timeframe = _timeframe_name(timeframe)
    parameters = (
        config if isinstance(config, PriceActionConfig)
        else PriceActionConfig.from_mapping(config)
    )
    cutoff = (
        _timestamp_value(calculated_at, "calculated_at")
        if calculated_at is not None
        else None
    )
    records = _normalise_candles(candles, normalized_timeframe, cutoff)

    if not records:
        empty_features = np.zeros(len(PRICE_ACTION_FEATURE_NAMES), dtype=np.float32)
        empty_mask = np.zeros(len(PRICE_ACTION_FEATURE_NAMES), dtype=np.float32)
        return {
            "version": PRICE_ACTION_VERSION,
            "schema_version": PRICE_ACTION_SCHEMA_VERSION,
            "dictionary": get_price_action_dictionary(),
            "timeframe": normalized_timeframe,
            "calculated_at": cutoff,
            "candle_count": 0,
            "atr_warmup_complete": False,
            "candles": [],
            "candle_features": [],
            "candle_types": [],
            "market_structure": {
                "pivots": [], "provisional_pivots": [], "swings": [], "relations": [],
                "higher_high": False, "lower_high": False,
                "higher_low": False, "lower_low": False,
                "uptrend_candidate": None, "downtrend_candidate": None,
                "range_candidate": None,
            },
            "levels": [],
            "patterns": [],
            "pattern_development": {"instances": [], "lifecycle_stage_codes": dict(PATTERN_STAGE_CODES)},
            "price_behavior": {"events": {name: None for name in PRICE_BEHAVIOR_EVENT_NAMES}, "measurements": {}},
            "market_context": {},
            "rolling_memory": {"candle_sequence": [], "context_scales": {"short": [], "medium": [], "long": []}, "valid_sequence_mask": []},
            "feature_names": list(PRICE_ACTION_FEATURE_NAMES),
            "feature_vector": empty_features,
            "feature_mask": empty_mask,
            "parameters": parameters.to_dict(),
        }

    atr_values = _atr_series(records, parameters.atr_period)
    candle_features = _normalised_candle_features(records, atr_values, parameters.atr_period)
    candle_types = _classify_candles(records, candle_features, parameters)
    pivots, provisional = _detect_pivots(
        records,
        atr_values,
        normalized_timeframe,
        parameters,
    )
    swings = _build_swings(pivots)
    market_structure = _market_structure(records, pivots, swings, parameters)
    market_structure["provisional_pivots"] = provisional

    levels = _cluster_levels(pivots, records, atr_values, parameters)
    levels.extend(
        _manual_levels(manual_zones, records, atr_values, parameters, cutoff)
    )
    events = _level_events(records, levels, atr_values, parameters)
    patterns = _single_candle_patterns(records, candle_features, atr_values, parameters)
    patterns.extend(_engulfing_patterns(records, max(float(atr_values[-1]), 1e-12)))
    patterns.extend(
        _multi_swing_patterns(
            records,
            pivots,
            swings,
            atr_values,
            parameters,
        )
    )
    behavior = _price_behavior(
        records,
        atr_values,
        events,
        market_structure,
        parameters,
    )
    events = behavior["events"]
    market_context = _market_context(
        records,
        atr_values,
        levels,
        market_structure,
        normalized_timeframe,
        parameters,
    )
    behavior_measurements = behavior.get("measurements", {})
    market_context["momentum"]["momentum_atr"] = behavior_measurements.get("momentum_atr")
    market_context["trend"]["trend_strength"] = behavior_measurements.get("trend_strength")
    pattern_development = _pattern_development(patterns)
    rolling_memory = _rolling_memory(records, candle_features, candle_types, pivots, normalized_timeframe, parameters)
    feature_vector, feature_mask = _feature_values(
        records,
        candle_features,
        candle_types,
        market_structure,
        levels,
        patterns,
        events,
        behavior,
        market_context,
        parameters,
    )

    return {
        "version": PRICE_ACTION_VERSION,
        "schema_version": PRICE_ACTION_SCHEMA_VERSION,
        "dictionary": get_price_action_dictionary(),
        "timeframe": normalized_timeframe,
        "calculated_at": cutoff if cutoff is not None else int(records[-1]["time"]) + TIMEFRAME_SECONDS[normalized_timeframe],
        "candle_count": len(records),
        "atr_warmup_complete": len(records) >= parameters.atr_period,
        "candles": [dict(item) for item in records],
        "atr_series": [float(value) for value in atr_values],
        "candle_features": [dict(item) for item in candle_features],
        "candle_types": [dict(item) for item in candle_types],
        "market_structure": market_structure,
        "levels": levels,
        "patterns": patterns,
        "pattern_development": pattern_development,
        "price_behavior": behavior,
        "market_context": market_context,
        "rolling_memory": rolling_memory,
        "feature_names": list(PRICE_ACTION_FEATURE_NAMES),
        "feature_vector": feature_vector,
        "feature_mask": feature_mask,
        "parameters": parameters.to_dict(),
    }


def analyze_multi_timeframe(
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    *,
    calculated_at: Optional[int] = None,
    config: Optional[PriceActionConfig | Mapping[str, Any]] = None,
    manual_zones_by_timeframe: Optional[Mapping[str, Sequence[Any]]] = None,
) -> Dict[str, Any]:
    """Analyze each supplied timeframe at one shared point-in-time cutoff."""
    if not isinstance(candles_by_timeframe, Mapping):
        raise PriceActionValidationError("candles_by_timeframe must be a mapping.")
    parameters = (
        config if isinstance(config, PriceActionConfig)
        else PriceActionConfig.from_mapping(config)
    )
    results: Dict[str, Any] = {}
    for raw_timeframe, candles in candles_by_timeframe.items():
        timeframe = _timeframe_name(raw_timeframe)
        results[timeframe] = analyze_price_action(
            candles,
            timeframe=timeframe,
            calculated_at=calculated_at,
            config=parameters,
            manual_zones=(
                manual_zones_by_timeframe.get(timeframe, [])
                if isinstance(manual_zones_by_timeframe, Mapping)
                else None
            ),
        )
    timeframe_context = {}
    for timeframe, result in results.items():
        context = result.get("market_context", {})
        timeframe_context[timeframe] = {
            "uptrend_candidate": result.get("market_structure", {}).get("uptrend_candidate"),
            "downtrend_candidate": result.get("market_structure", {}).get("downtrend_candidate"),
            "volatility": context.get("volatility", {}).get("atr_to_history_median"),
            "nearest_support_distance_atr": context.get("relative_price_distance", {}).get("nearest_support_distance_atr"),
            "nearest_resistance_distance_atr": context.get("relative_price_distance", {}).get("nearest_resistance_distance_atr"),
        }

    return {
        "version": PRICE_ACTION_VERSION,
        "schema_version": PRICE_ACTION_SCHEMA_VERSION,
        "calculated_at": calculated_at,
        "timeframes": results,
        "timeframe_context": timeframe_context,
    }


# ============================================================================
# USER TRADING PROFILE
# ============================================================================

def _trade_decision_time(trade: Any) -> Optional[int]:
    for field_name in (
        "decision_time",
        "prediction_time",
        "entry_candle_time",
        "entry_time",
        "time",
        "timestamp",
    ):
        value = _get_value(trade, field_name)
        if callable(value):
            try:
                value = value()
            except TypeError:
                value = None
        timestamp = _finite_int(value)
        if timestamp is not None:
            return timestamp
    return None


def _trade_timeframe(trade: Any) -> Optional[str]:
    for field_name in ("entry_timeframe", "timeframe", "setup_timeframe"):
        value = _get_value(trade, field_name)
        if value is not None:
            normalized = str(value).strip().upper()
            if normalized in TIMEFRAME_SECONDS:
                return normalized
    return None


def _trade_direction(trade: Any) -> Optional[str]:
    value = str(_get_value(trade, "direction", "")).strip().upper()
    if value in {"BUY", "LONG"}:
        return "LONG"
    if value in {"SELL", "SHORT"}:
        return "SHORT"
    return None


def _trade_outcome_as_of(trade: Any, as_of: Optional[int]) -> Optional[str]:
    outcome = str(
        _get_value(trade, "actual_outcome", _get_value(trade, "outcome", ""))
    ).strip().upper()
    if outcome not in {"TP", "SL"}:
        return None
    end_time = _finite_int(_get_value(trade, "end_time"))
    if end_time is None or (as_of is not None and end_time > as_of):
        return None
    return outcome


def analyze_user_trading_profile(
    manual_trades: Sequence[Any],
    candles_by_timeframe: Mapping[str, Sequence[Any]],
    *,
    calculated_at: Optional[int] = None,
    config: Optional[PriceActionConfig | Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Infer observed user trading behavior without choosing a strategy.

    Each trade is compared with market observations available by its decision
    time. Trades after ``calculated_at`` are excluded. Outcome statistics are
    returned separately and only when their end time is known by the cutoff.
    """
    if isinstance(manual_trades, (str, bytes)) or not isinstance(manual_trades, Sequence):
        raise PriceActionValidationError("manual_trades must be a sequence.")
    if not isinstance(candles_by_timeframe, Mapping):
        raise PriceActionValidationError("candles_by_timeframe must be a mapping.")

    parameters = (
        config if isinstance(config, PriceActionConfig)
        else PriceActionConfig.from_mapping(config)
    )
    cutoff = (
        _timestamp_value(calculated_at, "calculated_at")
        if calculated_at is not None
        else None
    )

    observations: List[Dict[str, Any]] = []
    skipped: Dict[str, int] = {
        "missing_decision_time": 0,
        "future_trade": 0,
        "unsupported_timeframe": 0,
        "missing_market_history": 0,
    }
    outcomes: Dict[str, int] = {"TP": 0, "SL": 0}
    long_count = 0
    short_count = 0
    rr_values: List[float] = []
    decision_times: List[int] = []
    trend_count = 0
    range_count = 0
    trend_evaluable_count = 0
    counter_trend_count = 0
    direction_and_trend_evaluable_count = 0
    support_entry_count = 0
    support_evaluable_count = 0
    resistance_entry_count = 0
    resistance_evaluable_count = 0
    pattern_context_count = 0
    pattern_evaluable_count = 0
    pattern_counts: Dict[str, int] = {name: 0 for name in PATTERN_NAMES}
    pattern_evaluable_counts: Dict[str, int] = {name: 0 for name in PATTERN_NAMES}
    timeframe_counts: Dict[str, int] = {}

    for trade_index, trade in enumerate(manual_trades):
        decision_time = _trade_decision_time(trade)
        if decision_time is None:
            skipped["missing_decision_time"] += 1
            continue
        if cutoff is not None and decision_time > cutoff:
            skipped["future_trade"] += 1
            continue
        timeframe = _trade_timeframe(trade)
        if timeframe is None:
            skipped["unsupported_timeframe"] += 1
            continue
        source_candles = candles_by_timeframe.get(timeframe)
        if source_candles is None:
            skipped["missing_market_history"] += 1
            continue

        analysis = analyze_price_action(
            source_candles,
            timeframe=timeframe,
            calculated_at=decision_time,
            config=parameters,
            manual_zones=_get_value(trade, "zones", None),
        )
        if analysis["candle_count"] == 0:
            skipped["missing_market_history"] += 1
            continue

        direction = _trade_direction(trade)
        if direction == "LONG":
            long_count += 1
        elif direction == "SHORT":
            short_count += 1

        timeframe_counts[timeframe] = timeframe_counts.get(timeframe, 0) + 1
        decision_times.append(decision_time)

        market_structure = analysis["market_structure"]
        uptrend = market_structure.get("uptrend_candidate")
        downtrend = market_structure.get("downtrend_candidate")
        in_trend = bool(uptrend or downtrend) if uptrend is not None and downtrend is not None else None
        if in_trend is not None:
            trend_evaluable_count += 1
            if in_trend:
                trend_count += 1
                if direction is not None:
                    direction_and_trend_evaluable_count += 1
                    if direction == "LONG" and downtrend:
                        counter_trend_count += 1
                    elif direction == "SHORT" and uptrend:
                        counter_trend_count += 1
            elif market_structure.get("range_candidate") is True:
                range_count += 1

        entry_price = _finite_float(_get_value(trade, "entry", _get_value(trade, "entry_price")))
        if entry_price is not None:
            support_levels = [item for item in analysis["levels"] if item["source_type"] == "LOW"]
            resistance_levels = [item for item in analysis["levels"] if item["source_type"] == "HIGH"]
            if support_levels:
                support_evaluable_count += 1
                nearest_support = min(
                    support_levels,
                    key=lambda item: abs(entry_price - float(item["center"])),
                )
                if float(nearest_support["lower"]) <= entry_price <= float(nearest_support["upper"]):
                    support_entry_count += 1
            if resistance_levels:
                resistance_evaluable_count += 1
                nearest_resistance = min(
                    resistance_levels,
                    key=lambda item: abs(entry_price - float(item["center"])),
                )
                if float(nearest_resistance["lower"]) <= entry_price <= float(nearest_resistance["upper"]):
                    resistance_entry_count += 1

        known_pattern_results = [
            item for item in analysis["patterns"]
            if item.get("candidate_presence") is not None
        ]
        patterns_at_entry = [
            str(item["pattern_id"])
            for item in known_pattern_results
            if item.get("candidate_presence") is True
        ]
        for pattern_result in analysis["patterns"]:
            pattern_name = str(pattern_result.get("pattern_id", ""))
            if pattern_name in pattern_evaluable_counts and pattern_result.get("candidate_presence") is not None:
                pattern_evaluable_counts[pattern_name] += 1
                if pattern_result.get("candidate_presence") is True:
                    pattern_counts[pattern_name] += 1
        if known_pattern_results:
            pattern_evaluable_count += 1
            if patterns_at_entry:
                pattern_context_count += 1
        stop_price = _finite_float(_get_value(trade, "sl", _get_value(trade, "stop_loss")))
        target_price = _finite_float(_get_value(trade, "tp", _get_value(trade, "take_profit")))
        observed_rr = None
        if entry_price is not None and stop_price is not None and target_price is not None:
            risk = abs(entry_price - stop_price)
            reward = abs(target_price - entry_price)
            observed_rr = _safe_ratio(reward, risk)
            if observed_rr is not None:
                rr_values.append(observed_rr)

        observations.append(
            {
                "trade_index": trade_index,
                "decision_time": decision_time,
                "timeframe": timeframe,
                "direction": direction,
                "market_trend_state": (
                    "uptrend" if uptrend else "downtrend" if downtrend else "range" if market_structure.get("range_candidate") else "unknown"
                ),
                "pattern_ids_at_entry": patterns_at_entry,
                "observed_rr": observed_rr,
            }
        )

        outcome = _trade_outcome_as_of(trade, cutoff)
        if outcome is not None:
            outcomes[outcome] += 1

    trade_count = len(observations)
    ordered_decision_times = sorted(set(decision_times))
    interval_values = [
        ordered_decision_times[index] - ordered_decision_times[index - 1]
        for index in range(1, len(ordered_decision_times))
    ]
    known_direction_count = long_count + short_count
    profile_values: Dict[str, Optional[float]] = {
        "trade_count": float(trade_count),
        "long_trade_ratio": long_count / known_direction_count if known_direction_count else None,
        "short_trade_ratio": short_count / known_direction_count if known_direction_count else None,
        "trend_context_ratio": trend_count / trend_evaluable_count if trend_evaluable_count else None,
        "range_context_ratio": range_count / trend_evaluable_count if trend_evaluable_count else None,
        "counter_trend_ratio": counter_trend_count / direction_and_trend_evaluable_count if direction_and_trend_evaluable_count else None,
        "support_entry_ratio": support_entry_count / support_evaluable_count if support_evaluable_count else None,
        "resistance_entry_ratio": resistance_entry_count / resistance_evaluable_count if resistance_evaluable_count else None,
        "pattern_context_ratio": pattern_context_count / pattern_evaluable_count if pattern_evaluable_count else None,
        "mean_observed_rr": float(np.mean(rr_values)) if rr_values else None,
        "median_trade_interval_seconds": float(median(interval_values)) if interval_values else None,
    }
    for timeframe in TIMEFRAME_SECONDS:
        count = timeframe_counts.get(timeframe, 0)
        profile_values[f"timeframe_{timeframe.lower()}_ratio"] = (
            count / trade_count if trade_count else None
        )
    for pattern_name in PATTERN_NAMES:
        evaluated = pattern_evaluable_counts.get(pattern_name, 0)
        profile_values[f"pattern_{pattern_name.lower()}_entry_ratio"] = (
            pattern_counts.get(pattern_name, 0) / evaluated if evaluated else None
        )
    feature_values: List[float] = []
    feature_mask: List[float] = []
    for name in USER_PROFILE_FEATURE_NAMES:
        value, valid = _value_and_mask(profile_values.get(name))
        feature_values.append(value)
        feature_mask.append(valid)

    return {
        "version": PRICE_ACTION_VERSION,
        "calculated_at": cutoff,
        "trade_count": trade_count,
        "observations": observations,
        "preferences": {
            "feature_names": list(USER_PROFILE_FEATURE_NAMES),
            "feature_vector": np.asarray(feature_values, dtype=np.float32),
            "feature_mask": np.asarray(feature_mask, dtype=np.float32),
            "values": profile_values,
            "timeframe_counts": timeframe_counts,
            "pattern_counts": pattern_counts,
            "pattern_evaluable_counts": pattern_evaluable_counts,
        },
        "performance": {
            "known_outcome_count": outcomes["TP"] + outcomes["SL"],
            "tp_count": outcomes["TP"],
            "sl_count": outcomes["SL"],
            "tp_ratio": (
                outcomes["TP"] / (outcomes["TP"] + outcomes["SL"])
                if outcomes["TP"] + outcomes["SL"] > 0 else None
            ),
        },
        "skipped_trades": skipped,
        "parameters": parameters.to_dict(),
    }


# ============================================================================
# DICTIONARY AND SERIALIZATION HELPERS
# ============================================================================

def get_price_action_dictionary() -> Dict[str, Any]:
    """Return a detached, serializable description of the Price Action IDs."""
    return {
        "title": PRICE_ACTION_DICTIONARY["title"],
        "version": PRICE_ACTION_DICTIONARY["version"],
        "schema_version": PRICE_ACTION_DICTIONARY["schema_version"],
        "status": PRICE_ACTION_DICTIONARY["status"],
        "implementation_status": PRICE_ACTION_IMPLEMENTATION_STATUS,
        "theory_document_status": PRICE_ACTION_THEORY_STATUS,
        "atr_method": ATR_METHOD,
        "formulas": dict(PRICE_ACTION_FORMULAS),
        "sections": dict(PRICE_ACTION_DICTIONARY["sections"]),
        "pattern_ids": list(PRICE_ACTION_DICTIONARY["pattern_ids"]),
        "pattern_stage_codes": dict(PRICE_ACTION_DICTIONARY["pattern_stage_codes"]),
        "price_behavior_event_ids": list(PRICE_ACTION_DICTIONARY["price_behavior_event_ids"]),
        "numeric_only": True,
        "patterns_are_trade_signals": False,
        "causal_only": True,
        "feature_names": list(PRICE_ACTION_FEATURE_NAMES),
        "user_profile_feature_names": list(USER_PROFILE_FEATURE_NAMES),
    }


def price_action_metadata(
    config: Optional[PriceActionConfig | Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return metadata suitable for a training dataset or model checkpoint."""
    parameters = (
        config if isinstance(config, PriceActionConfig)
        else PriceActionConfig.from_mapping(config)
    )
    return {
        "dictionary": get_price_action_dictionary(),
        "parameters": parameters.to_dict(),
        "feature_names": list(PRICE_ACTION_FEATURE_NAMES),
        "feature_count": len(PRICE_ACTION_FEATURE_NAMES),
        "user_profile_feature_names": list(USER_PROFILE_FEATURE_NAMES),
        "user_profile_feature_count": len(USER_PROFILE_FEATURE_NAMES),
    }


# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "PRICE_ACTION_VERSION",
    "PRICE_ACTION_SCHEMA_VERSION",
    "PRICE_ACTION_IMPLEMENTATION_STATUS",
    "PRICE_ACTION_THEORY_STATUS",
    "ATR_METHOD",
    "TIMEFRAME_SECONDS",
    "CANDLE_FEATURE_NAMES",
    "PRICE_ACTION_FORMULAS",
    "PRICE_ACTION_DICTIONARY",
    "PRICE_ACTION_FEATURE_NAMES",
    "USER_PROFILE_FEATURE_NAMES",
    "PATTERN_NAMES",
    "PATTERN_STAGE_CODES",
    "PRICE_BEHAVIOR_EVENT_NAMES",
    "PriceActionError",
    "PriceActionValidationError",
    "PriceActionConfig",
    "analyze_price_action",
    "analyze_multi_timeframe",
    "analyze_user_trading_profile",
    "build_price_action_feature_row",
    "get_price_action_dictionary",
    "price_action_metadata",
]
