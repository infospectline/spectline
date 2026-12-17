"""Market structure analysis and AI-driven strategy evaluation for Spectline."""

# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

try:
    from .chart import TIMEFRAME_SECONDS
    from .runtime import RuntimeContext
except ImportError:
    from chart import TIMEFRAME_SECONDS
    from runtime import RuntimeContext


# ============================================================================
# CONFIGURATION
# ============================================================================

LEVEL_RECALC_INTERVAL = 20
MAX_LEVEL_CANDLES = 240
MAX_SWING_CANDLES = 80


# ============================================================================
# BASIC ANALYSIS HELPERS
# ============================================================================

def safe_float(value: Any) -> Optional[float]:
    """Convert a value to a finite float, or return None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(number):
        return None

    return number


def _safe_float(value: Any) -> Optional[float]:
    """Compatibility alias for code migrated from backend.py."""
    return safe_float(value)


def price_distance(a: float, b: float) -> float:
    """Return the relative distance between two prices."""
    return abs(a - b) / a if a else 0.0


def candle_body_ratio(candle: Dict[str, Any]) -> float:
    """Return the candle body size as a fraction of its full range."""
    candle_range = float(candle["high"]) - float(candle["low"])

    if candle_range <= 0:
        return 0.0

    return abs(
        float(candle["close"]) - float(candle["open"])
    ) / candle_range


# ============================================================================
# SUPPORT AND RESISTANCE ANALYSIS
# ============================================================================

def find_major_levels(
    data: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Find major support and resistance levels in the supplied candles."""
    if len(data) < 30:
        return []

    prices = [float(candle["close"]) for candle in data]

    lowest = min(prices)
    highest = max(prices)
    price_range = highest - lowest

    if price_range <= 0:
        return []

    candidates: List[Dict[str, Any]] = [
        {
            "price": lowest,
            "touches": 0,
            "strength": 100.0,
        },
        {
            "price": highest,
            "touches": 0,
            "strength": 100.0,
        },
    ]

    swing_window = max(5, min(15, len(prices) // 30))

    for index in range(
        swing_window,
        len(prices) - swing_window,
    ):
        price = prices[index]
        left = prices[index - swing_window:index]
        right = prices[index + 1:index + swing_window + 1]

        if price >= max(left) and price >= max(right):
            candidates.append({
                "price": price,
                "touches": 0,
                "strength": 0.0,
            })
        elif price <= min(left) and price <= min(right):
            candidates.append({
                "price": price,
                "touches": 0,
                "strength": 0.0,
            })

    touch_tolerance = price_range * 0.015

    for candidate in candidates:
        level = float(candidate["price"])
        touches = 0
        reactions = 0
        last_touch_index = -999

        for index, price in enumerate(prices):
            if abs(price - level) <= touch_tolerance:
                if index - last_touch_index >= 8:
                    touches += 1
                    last_touch_index = index

                    future_end = min(len(prices), index + 12)
                    future = prices[index + 1:future_end]

                    if future:
                        movement = max(
                            abs(future_price - level)
                            for future_price in future
                        )
                        if movement >= price_range * 0.04:
                            reactions += 1

        candidate["touches"] = touches
        candidate["strength"] = touches * 2.0 + reactions * 5.0

    candidates = [
        candidate
        for candidate in candidates
        if (
            candidate["price"] == lowest
            or candidate["price"] == highest
            or candidate["touches"] >= 2
        )
    ]

    candidates.sort(
        key=lambda candidate: float(candidate["strength"]),
        reverse=True,
    )

    minimum_spacing = price_range * 0.08

    low_candidate = next(
        candidate
        for candidate in candidates
        if float(candidate["price"]) == lowest
    )
    high_candidate = next(
        candidate
        for candidate in candidates
        if float(candidate["price"]) == highest
    )

    selected: List[Dict[str, Any]] = [
        {
            "price": lowest,
            "touches": int(low_candidate["touches"]),
            "strength": 100.0,
        },
        {
            "price": highest,
            "touches": int(high_candidate["touches"]),
            "strength": 100.0,
        },
    ]

    for candidate in candidates:
        price = float(candidate["price"])

        if (
            abs(price - lowest) < minimum_spacing
            or abs(price - highest) < minimum_spacing
        ):
            continue

        too_close = any(
            abs(price - float(existing["price"])) < minimum_spacing
            for existing in selected
        )

        if not too_close:
            selected.append(candidate)

    levels = [
        {
            "low": float(candidate["price"]),
            "high": float(candidate["price"]),
            "center": float(candidate["price"]),
            "touches": int(candidate["touches"]),
            "breakouts": 0,
            "reaction_strength": float(candidate["strength"]),
            "strength": float(candidate["strength"]),
        }
        for candidate in selected
    ]

    levels.sort(key=lambda level: float(level["center"]))
    return levels


def find_levels_for_view(
    data: Sequence[Dict[str, Any]],
    from_time: int,
    to_time: int,
) -> List[Dict[str, Any]]:
    """Calculate levels using only candles inside the requested chart view."""
    if not data:
        return []

    visible = [
        candle
        for candle in data
        if int(from_time) <= int(candle["time"]) <= int(to_time)
    ]

    if len(visible) < 30:
        return []

    return find_major_levels(visible)


def nearest_above(
    price: float,
    zones: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Return the nearest level strictly above the supplied price."""
    values = [
        zone
        for zone in zones
        if float(zone["center"]) > price
    ]

    if not values:
        return None

    return min(values, key=lambda zone: float(zone["center"]))


def nearest_below(
    price: float,
    zones: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Return the nearest level strictly below the supplied price."""
    values = [
        zone
        for zone in zones
        if float(zone["center"]) < price
    ]

    if not values:
        return None

    return max(values, key=lambda zone: float(zone["center"]))


# ============================================================================
# PRICE STRUCTURE ANALYSIS
# ============================================================================

def detect_zigzag_range(
    line_data: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, float]]:
    """Return the recent local-high and local-low range."""
    if len(line_data) < 5:
        return None

    recent = list(line_data[-50:])
    highs: List[float] = []
    lows: List[float] = []

    for index in range(1, len(recent) - 1):
        previous = float(recent[index - 1]["close"])
        current = float(recent[index]["close"])
        following = float(recent[index + 1]["close"])

        if current > previous and current > following:
            highs.append(current)

        if current < previous and current < following:
            lows.append(current)

    if not highs or not lows:
        return None

    return {
        "high": max(highs),
        "low": min(lows),
    }


def recent_swing_setup(
    data: Sequence[Dict[str, Any]],
    direction: str,
    level_price: float,
) -> Dict[str, Any]:
    """Return two recent structural lows for BUY or highs for SELL."""
    if len(data) < 2:
        return {"level": float(level_price)}

    recent = list(data[-min(len(data), MAX_SWING_CANDLES):])
    normalized_direction = str(direction).strip().upper()

    if normalized_direction in {"BUY", "LONG"}:
        lows = sorted(
            [
                {
                    "index": index,
                    "time": candle["time"],
                    "price": float(candle["low"]),
                }
                for index, candle in enumerate(recent)
            ],
            key=lambda item: item["price"],
        )[:2]

        if len(lows) < 2:
            lows = [
                {
                    "index": max(0, len(recent) - 2),
                    "time": recent[-2]["time"],
                    "price": float(recent[-2]["low"]),
                },
                {
                    "index": len(recent) - 1,
                    "time": recent[-1]["time"],
                    "price": float(recent[-1]["low"]),
                },
            ]

        lows.sort(key=lambda item: item["index"])
        return {
            "low1": copy.deepcopy(lows[0]),
            "low2": copy.deepcopy(lows[1]),
            "level": float(level_price),
        }

    highs = sorted(
        [
            {
                "index": index,
                "time": candle["time"],
                "price": float(candle["high"]),
            }
            for index, candle in enumerate(recent)
        ],
        key=lambda item: item["price"],
        reverse=True,
    )[:2]

    if len(highs) < 2:
        highs = [
            {
                "index": max(0, len(recent) - 2),
                "time": recent[-2]["time"],
                "price": float(recent[-2]["high"]),
            },
            {
                "index": len(recent) - 1,
                "time": recent[-1]["time"],
                "price": float(recent[-1]["high"]),
            },
        ]

    highs.sort(key=lambda item: item["index"])
    return {
        "high1": copy.deepcopy(highs[0]),
        "high2": copy.deepcopy(highs[1]),
        "level": float(level_price),
    }


def _recent_swing_setup(
    data: Sequence[Dict[str, Any]],
    direction: str,
    level_price: float,
) -> Dict[str, Any]:
    """Compatibility alias for the original backend function name."""
    return recent_swing_setup(data, direction, level_price)


def choose_model_level(
    price: float,
    levels: Sequence[Dict[str, Any]],
    direction: str,
) -> Optional[Dict[str, Any]]:
    """Choose the nearest structural level on the relevant side of price."""
    if not levels:
        return None

    normalized_direction = str(direction).strip().upper()

    if normalized_direction in {"BUY", "LONG"}:
        below = [
            level
            for level in levels
            if float(level.get("center", price)) <= price
        ]
        if below:
            return max(
                below,
                key=lambda level: float(level.get("center", price)),
            )
    else:
        above = [
            level
            for level in levels
            if float(level.get("center", price)) >= price
        ]
        if above:
            return min(
                above,
                key=lambda level: float(level.get("center", price)),
            )

    return min(
        levels,
        key=lambda level: abs(float(level.get("center", price)) - price),
    )


def _choose_model_level(
    price: float,
    levels: Sequence[Dict[str, Any]],
    direction: str,
) -> Optional[Dict[str, Any]]:
    """Compatibility alias for the original backend function name."""
    return choose_model_level(price, levels, direction)


# ============================================================================
# AUTONOMOUS AI STRATEGY EVALUATION
# ============================================================================

import logging
import re
from datetime import datetime, timezone

LOGGER = logging.getLogger(__name__)
_MODEL_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,240}\.pth$", re.IGNORECASE)


def _resolve_ai_api(ai_api: Any = None) -> Any:
    """Return the public AI facade, importing it lazily when not supplied."""
    if ai_api is not None:
        return ai_api

    try:
        from . import ai as resolved_ai
    except ImportError:
        import ai as resolved_ai

    return resolved_ai


def _candle_field(candle: Any, field_name: str) -> Any:
    """Read a candle field from a mapping or an object."""
    if isinstance(candle, Mapping):
        return candle.get(field_name)
    return getattr(candle, field_name, None)


def _timestamp_seconds(value: Any) -> Optional[int]:
    """Normalize a supported timestamp to UTC epoch seconds."""
    if value is None or isinstance(value, bool):
        return None

    number = safe_float(value)
    if number is not None:
        if abs(number) >= 100_000_000_000:
            number /= 1000.0
        if number < 0:
            return None
        return int(number)

    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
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


def _closed_candles_by_timeframe(
    runtime: RuntimeContext,
    visible_candles: Sequence[Any],
    decision_time: int,
) -> Dict[str, List[Any]]:
    """Collect only candles that were fully closed by the decision timestamp."""
    sources: Dict[str, List[Any]] = {str(key).upper(): [] for key in TIMEFRAME_SECONDS}

    def add_source(raw_timeframe: Any, raw_candles: Any) -> None:
        timeframe = str(raw_timeframe).strip().upper()
        if timeframe not in TIMEFRAME_SECONDS:
            return
        if raw_candles is None:
            return
        if isinstance(raw_candles, (str, bytes)) or not isinstance(raw_candles, Sequence):
            raise TypeError(f"Candles for {timeframe} must be a sequence.")
        sources.setdefault(timeframe, []).extend(list(raw_candles))

    shared = getattr(runtime, "ai_market_candles", None)
    if isinstance(shared, Mapping):
        for timeframe, candles in shared.items():
            add_source(timeframe, candles)

    chart_sources = getattr(runtime, "chart_data_by_timeframe", None)
    if isinstance(chart_sources, Mapping):
        for timeframe, candles in chart_sources.items():
            add_source(timeframe, candles)

    m1_data = getattr(runtime, "m1_data", None)
    if m1_data:
        add_source("M1", m1_data)

    active_timeframe = str(runtime.active_timeframe).strip().upper()
    add_source(active_timeframe, visible_candles)

    closed: Dict[str, List[Any]] = {}
    target = int(decision_time)
    for timeframe, candles in sources.items():
        duration = int(TIMEFRAME_SECONDS[timeframe])
        unique: Dict[int, Any] = {}
        for candle in candles:
            timestamp = _timestamp_seconds(
                _candle_field(candle, "time")
                if _candle_field(candle, "time") is not None
                else _candle_field(candle, "timestamp")
            )
            if timestamp is None:
                raise ValueError(f"A {timeframe} candle has no valid timestamp.")
            if timestamp + duration <= target:
                # More recent sources overwrite duplicate timestamps.
                unique[timestamp] = candle
        closed[timeframe] = [unique[key] for key in sorted(unique)]

    return closed


def _calculate_atr(candles: Sequence[Any], period: int = 14) -> Optional[float]:
    """Calculate a point-in-time ATR estimate from already closed candles."""
    if len(candles) < 2:
        return None

    ranges: List[float] = []
    start = max(1, len(candles) - max(1, int(period)))
    for index in range(start, len(candles)):
        candle = candles[index]
        previous = candles[index - 1]
        high = safe_float(_candle_field(candle, "high"))
        low = safe_float(_candle_field(candle, "low"))
        previous_close = safe_float(_candle_field(previous, "close"))
        if high is None or low is None or previous_close is None or high < low:
            continue
        ranges.append(max(high - low, abs(high - previous_close), abs(low - previous_close)))

    if not ranges:
        return None
    value = sum(ranges) / len(ranges)
    return value if math.isfinite(value) and value > 0.0 else None


def _normalize_model_filename(value: Any) -> Optional[str]:
    """Validate one model filename without accepting an arbitrary path."""
    if value is None:
        return None
    filename = str(value).strip()
    if not filename or "/" in filename or "\\" in filename:
        return None
    if not _MODEL_FILENAME_RE.fullmatch(filename):
        return None
    return filename


def _model_selection(
    runtime: RuntimeContext,
    *,
    model_filename: Optional[str] = None,
    model_version_id: Optional[str] = None,
    require_approved: Optional[bool] = None,
) -> Dict[str, Any]:
    """Resolve the exact model selected for this runtime and its trust mode."""
    testing_state = getattr(runtime, "testing_analysis", None)
    selected = None
    if testing_state is not None:
        selected = (
            getattr(testing_state, "selected_model_filename", None)
            or getattr(testing_state, "selected_model", None)
        )

    explicit_filename = _normalize_model_filename(model_filename)
    if model_filename is not None and explicit_filename is None:
        raise ValueError("model_filename must be a safe .pth filename, not a path.")

    if selected:
        selected = _normalize_model_filename(selected)
        if selected is None:
            raise ValueError("The runtime-selected model filename is invalid.")
        if explicit_filename is not None and explicit_filename != selected:
            raise ValueError("The requested model does not match the model selected in TESTING.")
        explicit_filename = selected

    checkpoint = getattr(runtime, "ai_checkpoint", None)
    if not isinstance(checkpoint, Mapping):
        checkpoint = {}

    if explicit_filename is None and model_version_id is None:
        for field_name in ("model_filename", "loaded_from", "model_path"):
            candidate = checkpoint.get(field_name)
            if candidate:
                # Checkpoint paths are metadata, not caller-provided paths.
                candidate_name = str(candidate).replace("\\", "/").rsplit("/", 1)[-1]
                explicit_filename = _normalize_model_filename(candidate_name)
                if explicit_filename:
                    break

    if model_version_id is None:
        for field_name in ("model_version_id", "version_id"):
            candidate = checkpoint.get(field_name)
            if candidate is not None and str(candidate).strip():
                model_version_id = str(candidate).strip()
                break

    if explicit_filename is not None and model_version_id is not None:
        # A selected filename takes precedence only when the version belongs to the same checkpoint.
        checkpoint_version = checkpoint.get("model_version_id") or checkpoint.get("version_id")
        if checkpoint_version is not None and str(checkpoint_version) == str(model_version_id):
            model_version_id = None
        else:
            raise ValueError("Specify one exact model filename or model version, not both.")

    if require_approved is None:
        # A model explicitly selected in the historical TESTING view may be a DRAFT.
        approved_required = not bool(explicit_filename and selected)
    else:
        approved_required = bool(require_approved)

    if selected and approved_required and not bool(checkpoint.get("approved", False)):
        # An explicit caller can enforce approval; do not silently downgrade that request.
        approved_required = True

    return {
        "model_filename": explicit_filename,
        "model_version_id": model_version_id,
        "require_approved": approved_required,
        "selected_in_testing": bool(selected),
    }


def set_pending_setup(runtime: RuntimeContext, setup: Mapping[str, Any]) -> None:
    """Store a legacy setup payload for compatibility; autonomous inference ignores it."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")
    if not isinstance(setup, Mapping):
        raise TypeError("setup must be a mapping.")
    with runtime.lock:
        setattr(runtime, "_spectline_pending_setup", copy.deepcopy(dict(setup)))


def clear_pending_setup(runtime: RuntimeContext) -> None:
    """Remove a legacy pending setup without affecting autonomous model decisions."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")
    with runtime.lock:
        if hasattr(runtime, "_spectline_pending_setup"):
            delattr(runtime, "_spectline_pending_setup")


def _no_trade_decision(
    reason: str,
    levels: Sequence[Dict[str, Any]],
    model_available: bool,
    **extra: Any,
) -> Dict[str, Any]:
    """Build a consistent NO_TRADE result for unavailable or rejected predictions."""
    return {
        "action": "NO_TRADE",
        "decision": "NO_TRADE",
        "status": "NO_TRADE",
        "trade_allowed": False,
        "reason": str(reason),
        "levels": copy.deepcopy(list(levels)),
        "model_available": bool(model_available),
        "prediction": None,
        **extra,
    }


def _decision_threshold(
    probability_threshold: Optional[float],
    confidence_threshold: Optional[float],
) -> Optional[float]:
    """Resolve the new confidence threshold and its legacy parameter alias."""
    legacy = safe_float(probability_threshold)
    current = safe_float(confidence_threshold)
    if probability_threshold is not None and legacy is None:
        raise ValueError("probability_threshold must be a finite number between 0 and 1.")
    if confidence_threshold is not None and current is None:
        raise ValueError("confidence_threshold must be a finite number between 0 and 1.")
    if legacy is not None and current is not None and not math.isclose(legacy, current, abs_tol=1e-12):
        raise ValueError("probability_threshold and confidence_threshold cannot disagree.")
    selected = current if current is not None else legacy
    if selected is not None and not 0.0 <= selected <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1.")
    if selected is not None and selected <= 0.5:
        return None
    return selected


def evaluate_strategy(
    runtime: RuntimeContext,
    visible_candles: Sequence[Dict[str, Any]],
    ai_api: Any = None,
    level_recalc_interval: int = LEVEL_RECALC_INTERVAL,
    *,
    candidate_setup: Optional[Mapping[str, Any]] = None,
    probability_threshold: Optional[float] = None,
    confidence_threshold: Optional[float] = None,
    model_filename: Optional[str] = None,
    model_version_id: Optional[str] = None,
    persist_prediction: bool = False,
    require_approved: Optional[bool] = None,
    require_calibrated: bool = False,
    prediction_time: Any = None,
) -> Dict[str, Any]:
    """Create a complete trade decision directly from the autonomous market model.

    Legacy candidate_setup and pending-setup values are deliberately ignored.
    The model receives only closed market candles and predicts BUY or SELL.
    NO_TRADE is a runtime decision used when a prediction is rejected.
    """
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")

    threshold = _decision_threshold(probability_threshold, confidence_threshold)
    if isinstance(level_recalc_interval, bool) or int(level_recalc_interval) <= 0:
        raise ValueError("level_recalc_interval must be a positive integer.")

    session = runtime.current_session
    visible = list(visible_candles or [])
    if not visible:
        return _no_trade_decision(
            "No visible chart candles are available.",
            session.major_levels,
            runtime.ai_status == "loaded",
        )

    active_timeframe = str(runtime.active_timeframe).strip().upper()
    duration = TIMEFRAME_SECONDS.get(active_timeframe)
    if duration is None:
        return _no_trade_decision(
            f"Unsupported active timeframe: {active_timeframe}.",
            session.major_levels,
            runtime.ai_status == "loaded",
        )

    candle_times: List[int] = []
    for index, candle in enumerate(visible):
        timestamp_value = _candle_field(candle, "time")
        if timestamp_value is None:
            timestamp_value = _candle_field(candle, "timestamp")
        timestamp = _timestamp_seconds(timestamp_value)
        if timestamp is None:
            return _no_trade_decision(
                f"Chart candle at index {index} has an invalid timestamp.",
                session.major_levels,
                runtime.ai_status == "loaded",
            )
        if candle_times and timestamp <= candle_times[-1]:
            return _no_trade_decision(
                "Visible chart candles are not strictly chronological.",
                session.major_levels,
                runtime.ai_status == "loaded",
            )
        candle_times.append(timestamp)

    current_candle = visible[-1]
    current_price = safe_float(_candle_field(current_candle, "close"))
    if current_price is None or current_price <= 0.0:
        return _no_trade_decision(
            "The latest visible chart candle has an invalid closing price.",
            session.major_levels,
            runtime.ai_status == "loaded",
        )

    decision_time = int(candle_times[-1]) + int(duration)

    current_index = int(session.current_index)
    cached_levels = session.cached_strategy_levels
    last_calculation_index = int(session.last_level_calculation_index)
    if (
        last_calculation_index < 0
        or current_index - last_calculation_index >= int(level_recalc_interval)
    ):
        # All candles in visible are already available at the current decision time.
        cached_levels = find_major_levels(visible[-min(MAX_LEVEL_CANDLES, len(visible)):])
        session.cached_strategy_levels = cached_levels
        session.last_level_calculation_index = current_index
    session.major_levels = cached_levels

    try:
        candles_by_timeframe = _closed_candles_by_timeframe(
            runtime,
            visible,
            decision_time,
        )
        active_closed = candles_by_timeframe.get(active_timeframe, [])
        if not active_closed:
            return _no_trade_decision(
                "No fully closed candles are available for the active timeframe.",
                session.major_levels,
                runtime.ai_status == "loaded",
                decision_time=decision_time,
            )

        latest_active_time = _timestamp_seconds(
            _candle_field(active_closed[-1], "time")
            if _candle_field(active_closed[-1], "time") is not None
            else _candle_field(active_closed[-1], "timestamp")
        )
        if latest_active_time != candle_times[-1]:
            raise ValueError("The latest active-timeframe candle does not match the chart decision point.")

        selection = _model_selection(
            runtime,
            model_filename=model_filename,
            model_version_id=model_version_id,
            require_approved=require_approved,
        )
        if selection["model_filename"] is None and selection["model_version_id"] is None:
            return _no_trade_decision(
                "No exact model is selected or identified in the runtime checkpoint.",
                session.major_levels,
                False,
                decision_time=decision_time,
            )

        api = _resolve_ai_api(ai_api)
        predictor = getattr(api, "predict_market_from_context", None)
        if not callable(predictor):
            raise AttributeError("The AI API does not expose predict_market_from_context().")

        prediction_kwargs: Dict[str, Any] = {
            "market": runtime.market,
            "identity": runtime.identity,
            "target_time": decision_time,
            "require_approved": selection["require_approved"],
            "persist": bool(persist_prediction),
        }
        if selection["model_filename"] is not None:
            prediction_kwargs["model_filename"] = selection["model_filename"]
        elif selection["model_version_id"] is not None:
            prediction_kwargs["model_version_id"] = selection["model_version_id"]
        if threshold is not None:
            prediction_kwargs["confidence_threshold"] = float(threshold)
        if prediction_time is not None:
            prediction_kwargs["prediction_time"] = prediction_time

        raw_prediction = predictor(candles_by_timeframe, **prediction_kwargs)
        if not isinstance(raw_prediction, Mapping):
            raise TypeError("The autonomous inference API returned a non-mapping prediction.")
        prediction: Dict[str, Any] = copy.deepcopy(dict(raw_prediction))

        prediction_market = str(prediction.get("market", runtime.market)).strip().upper()
        if prediction_market != runtime.market:
            raise ValueError("The model prediction belongs to a different MARKET.")

        reported_decision_time = _timestamp_seconds(
            prediction.get("decision_time", prediction.get("target_time"))
        )
        feature_as_of_time = _timestamp_seconds(
            prediction.get("feature_as_of_time", prediction.get("decision_time"))
        )
        if reported_decision_time != decision_time or feature_as_of_time is None or feature_as_of_time > decision_time:
            raise ValueError("The model prediction does not match the current point-in-time decision.")

        action = str(prediction.get("action", "NO_TRADE")).strip().upper()
        predicted_action = str(
            prediction.get("predicted_action", action if action in {"BUY", "SELL"} else "")
        ).strip().upper()
        if action not in {"NO_TRADE", "BUY", "SELL"}:
            raise ValueError("The model returned an unsupported decision action.")
        if predicted_action not in {"BUY", "SELL"}:
            raise ValueError("The model did not return a valid BUY/SELL predicted action.")
        if action in {"BUY", "SELL"} and action != predicted_action:
            raise ValueError("The model decision does not match its predicted action.")

        confidence = safe_float(prediction.get("confidence"))
        if confidence is None or not 0.0 <= confidence <= 1.0:
            raise ValueError("The model returned an invalid confidence value.")

        action_probabilities = prediction.get("action_probabilities")
        if not isinstance(action_probabilities, Mapping):
            raise ValueError("The model did not return BUY/SELL probabilities.")
        supplied_probabilities: Dict[str, Any] = {}
        for key, raw_value in action_probabilities.items():
            normalized_name = str(key).strip().upper()
            if normalized_name in supplied_probabilities:
                raise ValueError("The model returned duplicate action probability names.")
            supplied_probabilities[normalized_name] = raw_value
        if set(supplied_probabilities) != {"BUY", "SELL"}:
            raise ValueError("The model action probabilities must contain only BUY and SELL.")

        normalized_probabilities: Dict[str, float] = {}
        for name in ("BUY", "SELL"):
            value = safe_float(supplied_probabilities.get(name))
            if value is None or not 0.0 <= value <= 1.0:
                raise ValueError(f"The model returned an invalid {name} probability.")
            normalized_probabilities[name] = value
        if not math.isclose(
            sum(normalized_probabilities.values()),
            1.0,
            rel_tol=1e-4,
            abs_tol=1e-4,
        ):
            raise ValueError("The model BUY/SELL probabilities do not sum to one.")
        if max(normalized_probabilities, key=normalized_probabilities.get) != predicted_action:
            raise ValueError("The predicted action does not match the BUY/SELL probabilities.")
        if not math.isclose(
            confidence,
            max(normalized_probabilities.values()),
            rel_tol=1e-4,
            abs_tol=1e-4,
        ):
            raise ValueError("The model confidence does not match its action probabilities.")

        reported_threshold = safe_float(prediction.get("confidence_threshold"))
        effective_threshold = threshold if threshold is not None else reported_threshold
        threshold_rejected = False
        if effective_threshold is not None:
            if not 0.5 < effective_threshold <= 1.0:
                raise ValueError("The two-class confidence threshold must be greater than 0.5 and at most 1.0.")
            expected_action = predicted_action if confidence >= effective_threshold else "NO_TRADE"
            if action != expected_action:
                raise ValueError("The model decision does not match its BUY/SELL confidence threshold.")
            threshold_rejected = action == "NO_TRADE" and confidence < effective_threshold
        if threshold_rejected:
            prediction["threshold_rejected"] = True

        calibrated = bool(prediction.get("is_calibrated", False))
        if require_calibrated and not calibrated:
            action = "NO_TRADE"
            prediction["calibration_rejected"] = True

        prediction["action"] = action
        prediction["predicted_action"] = predicted_action
        prediction["status"] = "TRADE_PROPOSAL" if action in {"BUY", "SELL"} else "NO_TRADE"
        prediction["decision"] = prediction["status"]
        prediction["trade_allowed"] = action in {"BUY", "SELL"}

        reference_price = safe_float(prediction.get("reference_price"))
        atr = safe_float(prediction.get("atr"))
        if reference_price is None or reference_price <= 0.0:
            reference_price = current_price
        if atr is None or atr <= 0.0:
            atr = _calculate_atr(active_closed)
        if atr is None or atr <= 0.0:
            raise ValueError("The inference result has no valid point-in-time ATR value.")

        entry = safe_float(prediction.get("entry", prediction.get("entry_price")))
        stop_loss = safe_float(prediction.get("stop_loss", prediction.get("sl")))
        take_profit = safe_float(prediction.get("take_profit", prediction.get("tp")))

        if action in {"BUY", "SELL"}:
            if entry is None or stop_loss is None or take_profit is None:
                raise ValueError("A BUY/SELL prediction must contain ENTRY, SL and TP prices.")
            if min(entry, stop_loss, take_profit) <= 0.0:
                raise ValueError("Predicted trade prices must be positive.")
            if action == "BUY" and not stop_loss < entry < take_profit:
                raise ValueError("Predicted BUY levels do not satisfy SL < ENTRY < TP.")
            if action == "SELL" and not take_profit < entry < stop_loss:
                raise ValueError("Predicted SELL levels do not satisfy TP < ENTRY < SL.")
            entry_offset = (entry - reference_price) / atr
            stop_offset = (stop_loss - reference_price) / atr
            target_offset = (take_profit - reference_price) / atr
        else:
            entry = stop_loss = take_profit = None
            entry_offset = stop_offset = target_offset = None

        # Compatibility aliases consumed by the existing trading.py execution path.
        # These anchors are display references only; the model predicts ENTRY, SL and TP.
        prediction.update({
            "setup_probability": confidence,
            "setup_quality_probability": confidence,
            "direction_probabilities": copy.deepcopy(normalized_probabilities),
            "setup_timeframe": active_timeframe,
            "entry_timeframe": active_timeframe,
            "decision_time": decision_time,
            "price_offsets_atr": {
                "entry": entry_offset,
                "sl": stop_offset,
                "tp": target_offset,
                "level": 0.0,
                "focus_1": 0.0,
                "focus_2": 0.0,
                "breakout": 0.0,
            },
        })
        if prediction.get("predicted_probability_at_entry") is None:
            prediction["predicted_probability_at_entry"] = prediction.get("tp_before_sl_probability")
        prediction.setdefault("predicted_at", prediction.get("prediction_time", decision_time))
        prediction.setdefault("model_filename", selection["model_filename"])
        prediction.setdefault("model_version_id", selection["model_version_id"])

        session.model_available = True
        session.last_model_signal = {
            "time": decision_time,
            "decision_time": decision_time,
            "price": reference_price,
            "current_price": reference_price,
            "atr": atr,
            "action": action,
            "prediction": copy.deepcopy(prediction),
            "model_filename": prediction.get("model_filename"),
            "model_version_id": prediction.get("model_version_id"),
            "status": "NO_TRADE" if action == "NO_TRADE" else "TRADE_PROPOSAL",
        }
        session.last_prediction = copy.deepcopy(prediction)
        session.last_prediction_time = decision_time

        if candidate_setup is not None:
            prediction["legacy_candidate_ignored"] = True

        if action == "NO_TRADE":
            if prediction.get("threshold_rejected"):
                threshold_label = (
                    f"{effective_threshold:.2%}"
                    if effective_threshold is not None
                    else "the configured threshold"
                )
                reason = f"The BUY/SELL confidence did not meet {threshold_label}."
            elif prediction.get("calibration_rejected"):
                reason = "The model prediction was rejected because calibration is required."
            else:
                reason = "The autonomous model decision is NO_TRADE."
        else:
            reason = (
                f"Autonomous {action} decision | confidence: {confidence:.2%}"
                f" | ENTRY: {entry:.8g} | SL: {stop_loss:.8g} | TP: {take_profit:.8g}"
            )
        if not calibrated:
            reason += " | confidence calibration is not verified"

        return {
            "action": action,
            "decision": "TRADE" if action in {"BUY", "SELL"} else "NO_TRADE",
            "status": "TRADE_PROPOSAL" if action in {"BUY", "SELL"} else "NO_TRADE",
            "trade_allowed": action in {"BUY", "SELL"},
            "predicted_action": predicted_action,
            "reason": reason,
            "levels": copy.deepcopy(session.major_levels),
            "model_available": True,
            "confidence": confidence,
            "action_probabilities": normalized_probabilities,
            "decision_time": decision_time,
            "current_price": reference_price,
            "atr": atr,
            "entry": entry,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "model_filename": prediction.get("model_filename"),
            "model_version_id": prediction.get("model_version_id"),
            "prediction": prediction,
            "legacy_candidate_ignored": candidate_setup is not None,
        }

    except Exception as error:
        LOGGER.warning(
            "Autonomous strategy prediction rejected for %s at %s: %s",
            runtime.market,
            decision_time,
            error,
        )
        session.last_model_signal = {
            "time": decision_time,
            "decision_time": decision_time,
            "price": current_price,
            "current_price": current_price,
            "status": "PREDICTION_REJECTED",
            "error": str(error),
        }
        return _no_trade_decision(
            f"Autonomous inference rejected the decision: {error}",
            session.major_levels,
            False,
            decision_time=decision_time,
            current_price=current_price,
        )


def evaluate_setup(
    runtime: RuntimeContext,
    setup: Mapping[str, Any],
    visible_candles: Optional[Sequence[Dict[str, Any]]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Compatibility wrapper; supplied setup geometry is ignored by autonomous AI."""
    if not isinstance(setup, Mapping):
        raise TypeError("setup must be a mapping.")
    candles = visible_candles
    if candles is None:
        candles = runtime.get_chart_data()
    return evaluate_strategy(
        runtime,
        candles,
        candidate_setup=setup,
        **kwargs,
    )


# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "LEVEL_RECALC_INTERVAL",
    "MAX_LEVEL_CANDLES",
    "MAX_SWING_CANDLES",
    "safe_float",
    "price_distance",
    "candle_body_ratio",
    "find_major_levels",
    "find_levels_for_view",
    "nearest_above",
    "nearest_below",
    "detect_zigzag_range",
    "recent_swing_setup",
    "choose_model_level",
    "set_pending_setup",
    "clear_pending_setup",
    "evaluate_setup",
    "evaluate_strategy",
    "_safe_float",
    "_recent_swing_setup",
    "_choose_model_level",
]
