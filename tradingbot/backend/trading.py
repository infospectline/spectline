"""Autonomous AI trade execution and historical outcome management for Spectline."""

# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import copy
import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from .chart import TIMEFRAME_SECONDS
    from .runtime import RuntimeContext, TradingSessionState
    from .setups import save_ai_setup
    from .strategy import evaluate_strategy
except ImportError:
    from chart import TIMEFRAME_SECONDS
    from runtime import RuntimeContext, TradingSessionState
    from setups import save_ai_setup
    from strategy import evaluate_strategy


# ============================================================================
# CONFIGURATION
# ============================================================================

LOGGER = logging.getLogger(__name__)

DEFAULT_PROTECTION_TRIGGER_FRACTION = 0.33
DEFAULT_PROTECTION_SL_FRACTION = 0.05
DEFAULT_MIN_SETUP_PROBABILITY = float(
    os.getenv("SPECTLINE_PROBABILITY_THRESHOLD", "0.60")
)
if not math.isfinite(DEFAULT_MIN_SETUP_PROBABILITY) or not 0.5 < DEFAULT_MIN_SETUP_PROBABILITY <= 1.0:
    raise ValueError(
        "SPECTLINE_PROBABILITY_THRESHOLD must be greater than 0.5 and at most 1.0."
    )
DEFAULT_MODEL_TESTING_COOLDOWN = 0

LOWER_TIMEFRAME_PRIORITY = ("M5", "M1")

_PATTERN_ID_RE = re.compile(r"^\d{4}$")
_MODEL_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,123}\.pth$", re.IGNORECASE)


@dataclass(frozen=True)
class TradingConfig:
    """Execution settings used by one testing or virtual-trading run."""

    protection_trigger_fraction: float = DEFAULT_PROTECTION_TRIGGER_FRACTION
    protection_sl_fraction: float = DEFAULT_PROTECTION_SL_FRACTION
    min_setup_probability: float = DEFAULT_MIN_SETUP_PROBABILITY
    model_testing_cooldown: int = DEFAULT_MODEL_TESTING_COOLDOWN

    def __post_init__(self) -> None:
        numeric_fields = (
            self.protection_trigger_fraction,
            self.protection_sl_fraction,
            self.min_setup_probability,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in numeric_fields
        ):
            raise ValueError("TradingConfig probability and fraction values must be finite numbers.")

        if not 0.0 <= self.protection_trigger_fraction <= 1.0:
            raise ValueError("protection_trigger_fraction must be between 0 and 1.")
        if not 0.0 <= self.protection_sl_fraction <= 1.0:
            raise ValueError("protection_sl_fraction must be between 0 and 1.")
        if not 0.5 < self.min_setup_probability <= 1.0:
            raise ValueError("min_setup_probability must be greater than 0.5 and at most 1.0 for a two-class model.")
        if (
            isinstance(self.model_testing_cooldown, bool)
            or int(self.model_testing_cooldown) != self.model_testing_cooldown
            or self.model_testing_cooldown < 0
        ):
            raise ValueError("model_testing_cooldown must be a non-negative integer.")


# ============================================================================
# VALUE AND TIME HELPERS
# ============================================================================

def safe_float(value: Any) -> Optional[float]:
    """Convert a value to a finite float or return None."""
    if value is None or isinstance(value, bool):
        return None

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return result if math.isfinite(result) else None


def _safe_timestamp(value: Any) -> Optional[int]:
    """Convert a supported timestamp representation to UTC epoch seconds."""
    if value is None or isinstance(value, bool):
        return None

    numeric = safe_float(value)
    if numeric is not None:
        return int(numeric)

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

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.astimezone(timezone.utc).timestamp())


def _candle_value(candle: Any, key: str) -> Optional[float]:
    """Read one numeric candle field from a mapping or Candle object."""
    if isinstance(candle, Mapping):
        value = candle.get(key)
    else:
        value = getattr(candle, key, None)
    return safe_float(value)


def _candle_time(candle: Any) -> Optional[int]:
    """Read a candle timestamp from a mapping or Candle object."""
    if isinstance(candle, Mapping):
        value = candle.get("time")
    else:
        value = getattr(candle, "time", None)
    return _safe_timestamp(value)


def _validate_candle(candle: Any) -> Optional[Dict[str, Any]]:
    """Normalize and validate the OHLC fields required by trade execution."""
    timestamp = _candle_time(candle)
    open_price = _candle_value(candle, "open")
    high = _candle_value(candle, "high")
    low = _candle_value(candle, "low")
    close = _candle_value(candle, "close")

    if None in (timestamp, open_price, high, low, close):
        return None
    if high < low or high < max(open_price, close) or low > min(open_price, close):
        return None

    return {
        "time": int(timestamp),
        "open": float(open_price),
        "high": float(high),
        "low": float(low),
        "close": float(close),
    }


def _normalize_probability(value: Any) -> Optional[float]:
    """Normalize a probability represented as a fraction or percentage."""
    probability = safe_float(value)
    if probability is None:
        return None
    if 1.0 < probability <= 100.0:
        probability /= 100.0
    if not 0.0 <= probability <= 1.0:
        return None
    return float(probability)


def _prediction_probability(setup: Mapping[str, Any]) -> Optional[float]:
    """Read only the dedicated TP-before-SL prediction field."""
    candidates = [setup.get("predicted_probability_at_entry")]
    prediction = setup.get("prediction")
    if isinstance(prediction, Mapping):
        candidates.append(prediction.get("tp_before_sl_probability"))
        candidates.append(prediction.get("predicted_probability_at_entry"))

    candidates.append(setup.get("tp_before_sl_probability"))
    for candidate in candidates:
        normalized = _normalize_probability(candidate)
        if normalized is not None:
            return normalized
    return None


def _normalize_action_probabilities(value: Any) -> Optional[Dict[str, float]]:
    """Validate the two-class BUY/SELL probability distribution."""
    if not isinstance(value, Mapping):
        return None

    normalized: Dict[str, float] = {}
    for raw_name, raw_probability in value.items():
        name = str(raw_name).strip().upper()
        if name not in {"BUY", "SELL"} or name in normalized:
            return None
        probability = _normalize_probability(raw_probability)
        if probability is None:
            return None
        normalized[name] = probability

    if set(normalized) != {"BUY", "SELL"}:
        return None
    if not math.isclose(sum(normalized.values()), 1.0, rel_tol=1e-4, abs_tol=1e-4):
        return None
    return {"BUY": normalized["BUY"], "SELL": normalized["SELL"]}


def _build_trade_geometry(
    setup: Mapping[str, Any],
    *,
    entry_time: int,
    decision_time: int,
    entry_price: float,
    sl: float,
    tp: float,
) -> Optional[Dict[str, Any]]:
    """Build the same time-price geometry used by MANUAL SETUPS."""
    prediction = setup.get("prediction")
    prediction = prediction if isinstance(prediction, Mapping) else {}
    breakout = setup.get("breakout")
    breakout = breakout if isinstance(breakout, Mapping) else {}
    predicted_breakout = prediction.get("breakout")
    predicted_breakout = predicted_breakout if isinstance(predicted_breakout, Mapping) else {}
    breakout_candle = setup.get("breakout_candle")
    breakout_candle = breakout_candle if isinstance(breakout_candle, Mapping) else {}

    breakout_time = _safe_timestamp(setup.get("breakout_time"))
    if breakout_time is None:
        breakout_time = decision_time
    geometry_entry_time = _safe_timestamp(setup.get("geometry_entry_time"))
    if geometry_entry_time is None:
        geometry_entry_time = breakout_time
    if breakout_time > geometry_entry_time or geometry_entry_time > entry_time:
        return None

    breakout_price = None
    for candidate in (
        setup.get("breakout_price"),
        breakout.get("price"),
        prediction.get("breakout_price"),
        predicted_breakout.get("price"),
        setup.get("reference_price"),
        prediction.get("reference_price"),
        breakout_candle.get("close"),
    ):
        breakout_price = safe_float(candidate)
        if breakout_price is not None and breakout_price > 0.0:
            break
        breakout_price = None

    if breakout_price is None:
        return None

    return {
        "start_time": min(int(breakout_time), int(geometry_entry_time)),
        "end_time": None,
        "breakout": {"time": int(breakout_time), "price": float(breakout_price)},
        "entry": {"time": int(geometry_entry_time), "price": float(entry_price)},
        "sl": {"time": int(geometry_entry_time), "price": float(sl)},
        "tp": {"time": int(geometry_entry_time), "price": float(tp)},
    }


def _pattern_ids(setup: Mapping[str, Any]) -> List[str]:
    """Return unique, valid four-digit pattern identifiers from a setup."""
    supplied: List[Any] = []
    linked = setup.get("linked_pattern_ids", [])
    if isinstance(linked, Sequence) and not isinstance(linked, (str, bytes)):
        supplied.extend(linked)

    for field_name in ("pattern_id", "associated_pattern_id"):
        if setup.get(field_name) is not None:
            supplied.append(setup[field_name])

    result: List[str] = []
    for raw_value in supplied:
        text = str(raw_value).strip()
        if text.isdigit() and len(text) < 4:
            text = text.zfill(4)
        if _PATTERN_ID_RE.fullmatch(text) and text not in result:
            result.append(text)
    return result


# ============================================================================
# ACTIVE MODEL IDENTIFICATION
# ============================================================================

def _normalize_model_filename(value: Any) -> Optional[str]:
    """Extract and validate one .pth filename from model metadata."""
    if value is None or isinstance(value, bool):
        return None

    raw_value = str(value).strip()
    if not raw_value:
        return None

    filename = raw_value.replace("\\", "/").rsplit("/", 1)[-1]
    if not _MODEL_FILENAME_RE.fullmatch(filename):
        return None

    return filename


def _active_model_filename(
    runtime: RuntimeContext,
    setup: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """Return the exact .pth filename selected for the active AI test run."""
    setup = setup if isinstance(setup, Mapping) else {}
    testing_state = getattr(runtime, "testing_analysis", None)
    selected = None
    if testing_state is not None:
        selected = getattr(testing_state, "selected_model_filename", None)
        if not selected:
            selected = getattr(testing_state, "selected_model", None)

    setup_filename = _normalize_model_filename(setup.get("model_filename"))
    selected_filename = _normalize_model_filename(selected)
    if selected and selected_filename is None:
        return None
    if setup_filename and selected_filename and setup_filename != selected_filename:
        LOGGER.error("AI trade model does not match the model selected in TESTING.")
        return None
    if selected_filename:
        return selected_filename
    if setup_filename:
        return setup_filename

    checkpoint = runtime.ai_checkpoint
    if not isinstance(checkpoint, Mapping):
        return None
    for field_name in ("model_path", "loaded_from", "model_filename"):
        filename = _normalize_model_filename(checkpoint.get(field_name))
        if filename is not None:
            return filename
    return None

def _timeframe_candles(runtime: RuntimeContext, timeframe: str) -> List[Any]:
    """Return one timeframe's candles from the shared AI market archive."""
    archive = runtime.ai_market_candles
    if not isinstance(archive, Mapping):
        return []

    values = archive.get(timeframe, [])
    if values is None:
        return []
    try:
        return list(values)
    except TypeError:
        return []


def _current_bar_times(runtime: RuntimeContext) -> Tuple[Optional[int], Optional[int]]:
    """Return the current chart bar start and close timestamps."""
    candles = runtime.get_chart_data()
    session = runtime.current_session
    if not candles:
        return None, None

    index = min(max(int(session.current_index), 0), len(candles) - 1)
    candle_time = _candle_time(candles[index])
    duration = TIMEFRAME_SECONDS.get(runtime.active_timeframe)
    if candle_time is None or duration is None:
        return candle_time, None
    return candle_time, candle_time + int(duration)


# ============================================================================
# AI TESTING TRADE STATE
# ============================================================================

def _testing_state(runtime: RuntimeContext) -> Any:
    """Return the dedicated AI testing state when the runtime provides it."""
    return getattr(runtime, "testing_analysis", None)


def _ai_trade_records(runtime: RuntimeContext) -> Optional[List[Dict[str, Any]]]:
    """Return the mutable AI trade list without touching manual analysis data."""
    state = _testing_state(runtime)
    records = getattr(state, "current_trades", None) if state is not None else None
    return records if isinstance(records, list) else None


def _active_ai_trade(runtime: RuntimeContext) -> Optional[Dict[str, Any]]:
    """Find the latest open AI trade in the dedicated testing state."""
    records = _ai_trade_records(runtime)
    if records is not None:
        for trade in reversed(records):
            if not isinstance(trade, dict):
                continue
            result = str(trade.get("result", "")).strip().upper()
            status = str(trade.get("status", "")).strip().upper()
            if result == "OPEN" or status in {"OPEN", "ACTIVE"}:
                return trade
        return None
    return runtime.current_session.open_trade


def _store_runtime_ai_trade(
    runtime: RuntimeContext,
    trade: Mapping[str, Any],
) -> Dict[str, Any]:
    """Insert or replace one AI trade without changing MANUAL trade history."""
    payload = copy.deepcopy(dict(trade))
    records = _ai_trade_records(runtime)
    if records is None:
        runtime.current_session.open_trade = payload
        return copy.deepcopy(payload)

    trade_id = payload.get("id")
    with runtime.lock:
        for index, existing in enumerate(records):
            if not isinstance(existing, Mapping):
                continue
            if trade_id is not None and str(existing.get("id")) == str(trade_id):
                records[index] = payload
                return copy.deepcopy(records[index])
        recorder = getattr(runtime, "record_ai_testing_trade", None)
        if callable(recorder):
            recorder(payload)
            if records:
                return copy.deepcopy(records[-1])
        records.append(payload)
        return copy.deepcopy(records[-1])


def get_ai_trades(
    runtime: RuntimeContext,
    *,
    model_filename: Optional[str] = None,
    include_open: bool = True,
) -> List[Dict[str, Any]]:
    """Return AI trades from TESTING, optionally filtered to one exact model."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")
    expected = _normalize_model_filename(model_filename) if model_filename is not None else None
    records = _ai_trade_records(runtime) or []
    result: List[Dict[str, Any]] = []
    for trade in records:
        if not isinstance(trade, Mapping):
            continue
        if not include_open and str(trade.get("result", "")).upper() == "OPEN":
            continue
        if expected is not None and trade.get("model_filename") != expected:
            continue
        result.append(copy.deepcopy(dict(trade)))
    return result


def get_active_ai_trade(runtime: RuntimeContext) -> Optional[Dict[str, Any]]:
    """Return the currently open AI trade, if one exists."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")
    trade = _active_ai_trade(runtime)
    return copy.deepcopy(trade) if isinstance(trade, Mapping) else None

# ============================================================================
# TRADE CREATION
# ============================================================================

def open_trade_position(
    runtime: RuntimeContext,
    direction: str,
    price: float,
    setup: Optional[Dict[str, Any]] = None,
    *,
    opened_at: Optional[int] = None,
    config: Optional[TradingConfig] = None,
) -> Optional[Dict[str, Any]]:
    """Create and archive one model-generated AI trade in the TESTING state."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")
    if not isinstance(setup, dict):
        return None
    if config is not None and not isinstance(config, TradingConfig):
        raise TypeError("config must be a TradingConfig instance.")

    session = runtime.current_session
    if not session.trading_enabled or _active_ai_trade(runtime) is not None:
        return None

    normalized_direction = str(direction).strip().upper()
    if normalized_direction in {"LONG", "BUY"}:
        normalized_direction = "BUY"
    elif normalized_direction in {"SHORT", "SELL"}:
        normalized_direction = "SELL"
    else:
        return None

    entry_price = safe_float(setup.get("entry", setup.get("entry_price", price)))
    supplied_price = safe_float(price)
    sl = safe_float(setup.get("sl", setup.get("stop_loss")))
    tp = safe_float(setup.get("tp", setup.get("take_profit")))
    if entry_price is None or supplied_price is None or sl is None or tp is None:
        return None
    if not math.isclose(entry_price, supplied_price, rel_tol=1e-9, abs_tol=1e-9):
        LOGGER.warning("The supplied execution price does not match the model ENTRY price.")
        return None

    if normalized_direction == "BUY" and not (sl < entry_price < tp):
        return None
    if normalized_direction == "SELL" and not (tp < entry_price < sl):
        return None

    risk_distance = abs(entry_price - sl)
    tp_distance = abs(tp - entry_price)
    if risk_distance <= 0.0 or tp_distance <= 0.0:
        return None

    candles = runtime.get_chart_data()
    if opened_at is None:
        if not candles:
            return None
        bar_start, bar_close = _current_bar_times(runtime)
        opened_at = bar_close if bar_close is not None else bar_start

    entry_time = _safe_timestamp(opened_at)
    if entry_time is None:
        return None
    decision_time = _safe_timestamp(setup.get("decision_time", setup.get("predicted_at", entry_time)))
    if decision_time is None or decision_time > entry_time:
        return None

    low1 = setup.get("low1") if isinstance(setup.get("low1"), dict) else {}
    low2 = setup.get("low2") if isinstance(setup.get("low2"), dict) else {}
    high1 = setup.get("high1") if isinstance(setup.get("high1"), dict) else {}
    high2 = setup.get("high2") if isinstance(setup.get("high2"), dict) else {}

    if normalized_direction == "BUY":
        structural_values = [safe_float(low1.get("price")), safe_float(low2.get("price"))]
        structural_values = [value for value in structural_values if value is not None]
        structural_reference_price = min(structural_values) if structural_values else sl
        structural_reference_name = "model-derived lower structure"
        setup_swings = {
            "low1": copy.deepcopy(low1) if low1 else None,
            "low2": copy.deepcopy(low2) if low2 else None,
        }
    else:
        structural_values = [safe_float(high1.get("price")), safe_float(high2.get("price"))]
        structural_values = [value for value in structural_values if value is not None]
        structural_reference_price = max(structural_values) if structural_values else sl
        structural_reference_name = "model-derived upper structure"
        setup_swings = {
            "high1": copy.deepcopy(high1) if high1 else None,
            "high2": copy.deepcopy(high2) if high2 else None,
        }

    trade_config = config or TradingConfig()
    trigger_price = safe_float(setup.get("protection_trigger"))
    protected_sl = safe_float(setup.get("protection_sl"))
    if trigger_price is None:
        trigger_price = (
            entry_price + tp_distance * trade_config.protection_trigger_fraction
            if normalized_direction == "BUY"
            else entry_price - tp_distance * trade_config.protection_trigger_fraction
        )
    if protected_sl is None:
        protected_sl = (
            entry_price + tp_distance * trade_config.protection_sl_fraction
            if normalized_direction == "BUY"
            else entry_price - tp_distance * trade_config.protection_sl_fraction
        )
    if normalized_direction == "BUY":
        protection_levels_valid = entry_price <= protected_sl < trigger_price < tp
    else:
        protection_levels_valid = tp < trigger_price < protected_sl <= entry_price
    if not protection_levels_valid:
        return None

    predicted_probability = _prediction_probability(setup)
    predicted_at = _safe_timestamp(setup.get("predicted_at", setup.get("prediction_time", decision_time)))
    if predicted_probability is not None and (predicted_at is None or predicted_at > decision_time):
        predicted_probability = None
        predicted_at = None

    confidence = _normalize_probability(
        setup.get("confidence", setup.get("setup_quality_probability", setup.get("setup_probability")))
    )
    identity_data = runtime.identity.as_dict() if callable(getattr(runtime.identity, "as_dict", None)) else {}
    checkpoint = runtime.ai_checkpoint if isinstance(runtime.ai_checkpoint, Mapping) else {}
    model_filename = _active_model_filename(runtime, setup)
    if model_filename is None:
        LOGGER.error("Cannot open AI trade: no valid model filename matches the TESTING selection.")
        return None

    model_version_id = setup.get("model_version_id") or checkpoint.get("model_version_id")
    model_version = (
        setup.get("model_version")
        or checkpoint.get("model_version")
        or model_version_id
        or checkpoint.get("version")
        or checkpoint.get("trained_at")
    )
    prediction = setup.get("prediction") if isinstance(setup.get("prediction"), Mapping) else {}
    action_probabilities = setup.get("action_probabilities")
    if not isinstance(action_probabilities, Mapping):
        action_probabilities = prediction.get("action_probabilities", prediction.get("direction_probabilities", {}))
    normalized_probabilities = _normalize_action_probabilities(action_probabilities)
    if action_probabilities and normalized_probabilities is None:
        LOGGER.error("Cannot open AI trade with probabilities other than a valid BUY/SELL distribution.")
        return None
    if normalized_probabilities is not None:
        if max(normalized_probabilities, key=normalized_probabilities.get) != normalized_direction:
            LOGGER.error("Cannot open AI trade when its direction does not match the BUY/SELL probabilities.")
            return None
        action_probabilities = normalized_probabilities
    else:
        action_probabilities = {}

    trade_geometry = _build_trade_geometry(
        setup,
        entry_time=entry_time,
        decision_time=decision_time,
        entry_price=entry_price,
        sl=sl,
        tp=tp,
    )
    if trade_geometry is None:
        LOGGER.error("Cannot open AI trade without valid BREAKOUT, ENTRY, SL and TP geometry.")
        return None

    setup_snapshot = copy.deepcopy(setup)
    setup_snapshot.update({
        "direction": normalized_direction,
        "action": normalized_direction,
        "entry": entry_price,
        "sl": sl,
        "tp": tp,
        "model_filename": model_filename,
        "decision_time": decision_time,
        "feature_as_of_time": _safe_timestamp(setup.get("feature_as_of_time", prediction.get("feature_as_of_time"))),
        "breakout_time": trade_geometry["breakout"]["time"],
        "breakout_price": trade_geometry["breakout"]["price"],
        "trade_geometry": copy.deepcopy(trade_geometry),
    })
    if model_version_id is not None:
        setup_snapshot["model_version_id"] = str(model_version_id)

    trade = {
        "id": setup.get("id"),
        "status": "OPEN",
        "source": "AI",
        "trade_source": "ai",
        "market": runtime.market,
        "symbol": runtime.market,
        "direction": normalized_direction,
        "action": normalized_direction,
        "entry": entry_price,
        "entry_price": entry_price,
        "opened_at": entry_time,
        "entry_time": entry_time,
        "decision_time": decision_time,
        "feature_as_of_time": setup_snapshot.get("feature_as_of_time"),
        "sl": sl,
        "initial_sl": sl,
        "tp": tp,
        "risk_distance": risk_distance,
        "tp_distance": tp_distance,
        "reward_r_multiple": tp_distance / risk_distance,
        "protection_trigger": trigger_price,
        "protection_sl": protected_sl,
        "protection_trigger_fraction": trade_config.protection_trigger_fraction,
        "protection_sl_fraction": trade_config.protection_sl_fraction,
        "protected": False,
        "protected_at": None,
        "sl_before_protection": None,
        "sl_after_protection": None,
        "pattern": setup.get("pattern", "AUTONOMOUS MODEL SIGNAL"),
        "pattern_id": setup.get("pattern_id"),
        "linked_pattern_ids": _pattern_ids(setup),
        "entry_reason": setup.get("reason", "Autonomous model decision"),
        "setup_level": safe_float(setup.get("level")) or entry_price,
        "selected_level": copy.deepcopy(setup.get("selected_level")),
        "level_strength": safe_float(setup.get("level_strength")) or 0.0,
        "level_touches": int(safe_float(setup.get("level_touches")) or 0),
        "sl_basis": {
            "type": "MODEL",
            "reference": structural_reference_name,
            "reference_price": structural_reference_price,
            "buffer_percent": 0.0,
        },
        "breakout_time": trade_geometry["breakout"]["time"],
        "breakout_price": trade_geometry["breakout"]["price"],
        "breakout_index": setup.get("breakout_index"),
        "trade_geometry": copy.deepcopy(trade_geometry),
        "breakout_candle": copy.deepcopy(setup.get("breakout_candle")),
        "setup_swings": setup_swings,
        "setup_snapshot": setup_snapshot,
        "prediction": copy.deepcopy(dict(prediction)),
        "model_probabilities": copy.deepcopy(dict(action_probabilities)) if isinstance(action_probabilities, Mapping) else {},
        "action_probabilities": copy.deepcopy(dict(action_probabilities)) if isinstance(action_probabilities, Mapping) else {},
        "confidence": confidence,
        "setup_quality_probability": confidence,
        "predicted_probability_at_entry": predicted_probability,
        "predicted_at": predicted_at if predicted_probability is not None else None,
        "reference_price": safe_float(setup.get("reference_price", prediction.get("reference_price"))),
        "atr": safe_float(setup.get("atr", prediction.get("atr"))),
        "price_offsets_atr": copy.deepcopy(setup.get("price_offsets_atr", prediction.get("price_offsets_atr", {}))),
        "target_schema": setup.get("target_schema", prediction.get("target_schema")),
        "entry_fill_mode": "MODEL_PREDICTED_ENTRY_AT_DECISION_TIME",
        "entry_fill_assumption": "The predicted ENTRY price is treated as filled at the decision timestamp in this chart replay.",
        "end_time": None,
        "exit_price": None,
        "exit_reason": None,
        "actual_outcome": None,
        "realized_r": None,
        "result": "OPEN",
        "training_eligible": False,
        "model_symbol": runtime.market,
        "model_timeframe": runtime.active_timeframe,
        "model_filename": model_filename,
        "model_version": str(model_version) if model_version is not None else None,
        "model_version_id": str(model_version_id) if model_version_id is not None else None,
        "identity": identity_data,
        "user_id": runtime.user_id,
        "strategy_id": runtime.strategy_id,
        "tradingbot_id": runtime.tradingbot_id,
        "storage_status": "pending",
    }

    if normalized_direction == "BUY":
        if safe_float(low1.get("price")) is not None:
            trade["low1"] = float(low1["price"])
        if safe_float(low2.get("price")) is not None:
            trade["low2"] = float(low2["price"])
    else:
        if safe_float(high1.get("price")) is not None:
            trade["high1"] = float(high1["price"])
        if safe_float(high2.get("price")) is not None:
            trade["high2"] = float(high2["price"])

    saved_record = _persist_trade_to_setup_archive(runtime, trade)
    if saved_record is None:
        return None

    trade["id"] = int(saved_record["id"])
    trade["setup_snapshot"]["id"] = trade["id"]
    trade["storage_status"] = "stored"
    return _store_runtime_ai_trade(runtime, trade)

# ============================================================================
# SETUP ARCHIVE STORAGE
# ============================================================================

def _build_setup_archive_record(trade: Dict[str, Any]) -> Dict[str, Any]:
    """Build a complete AI SETUP record from one runtime AI trade."""
    snapshot = trade.get("setup_snapshot")
    record = copy.deepcopy(snapshot) if isinstance(snapshot, dict) else {}

    for field_name in ("trade_id", "setup_id", "trade_record_id", "runtime_trade_id"):
        record.pop(field_name, None)

    record_id = safe_float(trade.get("id"))
    if record_id is not None and record_id > 0 and record_id.is_integer():
        record["id"] = int(record_id)
    else:
        record.pop("id", None)

    action = str(trade.get("action", trade.get("direction", ""))).strip().upper()
    actual_outcome = trade.get("actual_outcome")
    if actual_outcome not in {"TP", "SL", "PROTECTED_SL", "BE", "AMBIGUOUS"}:
        actual_outcome = None

    record.update({
        "source": "AI",
        "trade_source": "ai",
        "market": trade.get("market", trade.get("model_symbol")),
        "model_symbol": trade.get("model_symbol", trade.get("market")),
        "direction": "LONG" if action == "BUY" else "SHORT" if action == "SELL" else action,
        "action": action,
        "setup_timeframe": record.get("setup_timeframe") or trade.get("model_timeframe"),
        "entry_timeframe": record.get("entry_timeframe") or trade.get("model_timeframe"),
        "zones": copy.deepcopy(record.get("zones", {})),
        "trade_geometry": copy.deepcopy(trade.get("trade_geometry", record.get("trade_geometry", {}))),
        "entry": safe_float(trade.get("entry_price", trade.get("entry"))),
        "sl": safe_float(trade.get("initial_sl", trade.get("sl"))),
        "current_sl": safe_float(trade.get("sl")),
        "tp": safe_float(trade.get("tp")),
        "entry_time": _safe_timestamp(trade.get("entry_time", trade.get("opened_at"))),
        "decision_time": _safe_timestamp(trade.get("decision_time")),
        "feature_as_of_time": _safe_timestamp(trade.get("feature_as_of_time")),
        "end_time": _safe_timestamp(trade.get("end_time")),
        "exit_price": safe_float(trade.get("exit_price")),
        "exit_reason": trade.get("exit_reason"),
        "result": trade.get("result", "OPEN"),
        "status": trade.get("status", "OPEN"),
        "actual_outcome": actual_outcome,
        "realized_r": safe_float(trade.get("realized_r")),
        "risk_distance": safe_float(trade.get("risk_distance")),
        "reward_r_multiple": safe_float(trade.get("reward_r_multiple")),
        "confidence": safe_float(trade.get("confidence")),
        "action_probabilities": copy.deepcopy(trade.get("action_probabilities", {})),
        "model_probabilities": copy.deepcopy(trade.get("model_probabilities", {})),
        "prediction": copy.deepcopy(trade.get("prediction", {})),
        "reference_price": safe_float(trade.get("reference_price")),
        "atr": safe_float(trade.get("atr")),
        "price_offsets_atr": copy.deepcopy(trade.get("price_offsets_atr", {})),
        "entry_fill_mode": trade.get("entry_fill_mode"),
        "entry_fill_assumption": trade.get("entry_fill_assumption"),
        "training_eligible": bool(trade.get("training_eligible", False)),
        "model_filename": trade.get("model_filename"),
        "model_version": trade.get("model_version"),
        "model_version_id": trade.get("model_version_id"),
    })
    return record

def _persist_trade_to_setup_archive(
    runtime: RuntimeContext,
    trade: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    record = _build_setup_archive_record(trade)

    try:
        model_filename = _normalize_model_filename(trade.get("model_filename"))
        if model_filename is None:
            raise ValueError(
                "The AI trade has no valid .pth filename; refusing to write it to another archive."
            )

        record["model_filename"] = model_filename
        saved_record = save_ai_setup(runtime.identity, model_filename, record)

        if not isinstance(saved_record, dict) or saved_record.get("id") is None:
            raise ValueError("The AI setup archive did not return a valid trade ID.")

        return saved_record

    except Exception:
        LOGGER.exception(
            "Could not save AI trade to its model-specific AI SETUP archive."
        )
        return None

# ============================================================================
# TRADE CLOSING AND POSITION MANAGEMENT
# ============================================================================

def close_trade(
    runtime: RuntimeContext,
    result: str,
    exit_price: float,
    exit_reason: str,
    *,
    end_time: Optional[int] = None,
    geometry_end_time: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Finalize the active AI trade and update its model-specific AI SETUP record."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")

    session = runtime.current_session
    trade = _active_ai_trade(runtime)
    legacy_storage = False
    if trade is None and _ai_trade_records(runtime) is None:
        trade = session.open_trade
        legacy_storage = trade is not None
    if trade is None:
        return None

    normalized_result = str(result).strip().upper()
    if normalized_result not in {"WIN", "LOSS", "BREAKEVEN", "AMBIGUOUS"}:
        raise ValueError("result must be WIN, LOSS, BREAKEVEN or AMBIGUOUS.")
    normalized_exit = safe_float(exit_price)
    if normalized_exit is None:
        raise ValueError("exit_price must be a finite number.")

    current_bar_start, current_bar_close = _current_bar_times(runtime)
    resolved_end_time = _safe_timestamp(end_time)
    if resolved_end_time is None:
        resolved_end_time = current_bar_close if current_bar_close is not None else current_bar_start
    if resolved_end_time is None:
        raise ValueError("The trade closure time could not be resolved.")

    entry_time = _safe_timestamp(trade.get("entry_time", trade.get("opened_at")))
    if entry_time is not None and resolved_end_time < entry_time:
        raise ValueError("end_time cannot precede entry_time.")

    closed_trade = copy.deepcopy(trade)
    closed_trade["exit"] = normalized_exit
    closed_trade["exit_price"] = normalized_exit
    closed_trade["end_time"] = resolved_end_time
    closed_trade["exit_reason"] = str(exit_reason)
    closed_trade["result"] = normalized_result
    closed_trade["status"] = "CLOSED"
    exit_reason_text = str(exit_reason).strip().upper()
    if normalized_result == "AMBIGUOUS":
        closed_trade["actual_outcome"] = "AMBIGUOUS"
    elif normalized_result == "BREAKEVEN":
        closed_trade["actual_outcome"] = "BE"
    elif "PROTECTED_SL" in exit_reason_text:
        closed_trade["actual_outcome"] = "PROTECTED_SL"
    else:
        closed_trade["actual_outcome"] = "TP" if normalized_result == "WIN" else "SL"
    closed_trade["training_eligible"] = normalized_result in {"WIN", "LOSS"}

    trade_geometry = closed_trade.get("trade_geometry")
    if not isinstance(trade_geometry, dict):
        trade_geometry = {}
    resolved_geometry_end = _safe_timestamp(geometry_end_time)
    if resolved_geometry_end is None:
        resolved_geometry_end = resolved_end_time
    trade_geometry["end_time"] = (
        int(resolved_geometry_end) if normalized_result in {"WIN", "LOSS"} else None
    )
    closed_trade["trade_geometry"] = trade_geometry
    setup_snapshot = closed_trade.get("setup_snapshot")
    if isinstance(setup_snapshot, dict):
        setup_snapshot["trade_geometry"] = copy.deepcopy(trade_geometry)

    risk_distance = safe_float(closed_trade.get("risk_distance")) or 0.0
    entry = safe_float(closed_trade.get("entry_price", closed_trade.get("entry")))
    direction = str(closed_trade.get("direction", "")).upper()
    if normalized_result == "AMBIGUOUS" or risk_distance <= 0.0 or entry is None:
        closed_trade["realized_r"] = None
    else:
        signed_move = normalized_exit - entry if direction == "BUY" else entry - normalized_exit
        closed_trade["realized_r"] = signed_move / risk_distance

    saved_record = _persist_trade_to_setup_archive(runtime, closed_trade)
    closed_trade["storage_status"] = "stored" if saved_record is not None else "error"

    if legacy_storage:
        session.trade_history.append(copy.deepcopy(closed_trade))
        session.last_trade_result = normalized_result
        session.open_trade = None
    else:
        _store_runtime_ai_trade(runtime, closed_trade)

    return copy.deepcopy(closed_trade)

def _trade_hit_flags(
    direction: str,
    candle: Mapping[str, Any],
    sl: float,
    tp: float,
) -> Tuple[bool, bool]:
    """Return whether one candle touches the active stop and target."""
    if direction == "BUY":
        return float(candle["low"]) <= sl, float(candle["high"]) >= tp
    return float(candle["high"]) >= sl, float(candle["low"]) <= tp


def _evaluate_trade_candle(
    trade: Dict[str, Any],
    candle: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate one candle against the position's current execution state."""
    direction = str(trade.get("direction", "")).upper()
    sl = safe_float(trade.get("sl"))
    tp = safe_float(trade.get("tp"))
    trigger = safe_float(trade.get("protection_trigger"))
    protected_sl = safe_float(trade.get("protection_sl"))

    if direction not in {"BUY", "SELL"} or sl is None or tp is None:
        return {"status": "invalid"}

    sl_hit, tp_hit = _trade_hit_flags(direction, candle, sl, tp)
    protected = bool(trade.get("protected"))

    if protected:
        if sl_hit and tp_hit:
            return {"status": "conflict", "reason": "SL_AND_TP_SAME_CANDLE"}
        if sl_hit:
            entry = safe_float(trade.get("entry_price", trade.get("entry")))
            signed_move = None
            if entry is not None:
                signed_move = sl - entry if direction == "BUY" else entry - sl
            result = (
                "BREAKEVEN"
                if signed_move is None or math.isclose(signed_move, 0.0, abs_tol=1e-12)
                else "WIN"
                if signed_move > 0.0
                else "LOSS"
            )
            return {
                "status": "closed",
                "result": result,
                "exit_price": sl,
                "exit_reason": "PROTECTED_SL",
            }
        if tp_hit:
            return {
                "status": "closed",
                "result": "WIN",
                "exit_price": tp,
                "exit_reason": "TP",
            }
        return {"status": "no_event"}

    trigger_hit = False
    protected_stop_hit = False
    if trigger is not None and protected_sl is not None:
        trigger_hit = (
            float(candle["high"]) >= trigger
            if direction == "BUY"
            else float(candle["low"]) <= trigger
        )
        protected_stop_hit = (
            float(candle["low"]) <= protected_sl
            if direction == "BUY"
            else float(candle["high"]) >= protected_sl
        )

    if sl_hit and (tp_hit or trigger_hit):
        return {"status": "conflict", "reason": "MULTIPLE_EXIT_EVENTS_SAME_CANDLE"}
    if tp_hit:
        return {
            "status": "closed",
            "result": "WIN",
            "exit_price": tp,
            "exit_reason": "TP",
        }
    if sl_hit:
        return {
            "status": "closed",
            "result": "LOSS",
            "exit_price": sl,
            "exit_reason": "SL",
        }
    if trigger_hit:
        if protected_stop_hit:
            return {
                "status": "conflict",
                "reason": "PROTECTION_TRIGGER_AND_PROTECTED_SL_SAME_CANDLE",
            }
        trade["sl_before_protection"] = sl
        trade["sl"] = protected_sl
        trade["sl_after_protection"] = protected_sl
        trade["protected"] = True
        trade["protected_at"] = int(candle["time"])
        return {"status": "updated", "event": "PROTECTION_ACTIVATED"}

    return {"status": "no_event"}


def _complete_lower_timeframe_candles(
    runtime: RuntimeContext,
    timeframe: str,
    parent_start: int,
    parent_end: int,
) -> Optional[List[Dict[str, Any]]]:
    """Return a complete, gap-free lower-timeframe partition of one parent bar."""
    parent_duration = parent_end - parent_start
    lower_duration = TIMEFRAME_SECONDS.get(timeframe)
    if lower_duration is None or lower_duration <= 0 or parent_duration % lower_duration:
        return None

    expected_times = list(range(parent_start, parent_end, lower_duration))
    by_time: Dict[int, Dict[str, Any]] = {}
    for raw_candle in _timeframe_candles(runtime, timeframe):
        normalized = _validate_candle(raw_candle)
        if normalized is None:
            continue
        timestamp = int(normalized["time"])
        if parent_start <= timestamp and timestamp + lower_duration <= parent_end:
            by_time[timestamp] = normalized

    if not expected_times or any(timestamp not in by_time for timestamp in expected_times):
        return None

    return [by_time[timestamp] for timestamp in expected_times]


def _process_lower_timeframe_path(
    trade: Dict[str, Any],
    candles: Sequence[Dict[str, Any]],
    timeframe: str,
) -> Dict[str, Any]:
    """Replay a complete lower-timeframe path without reading future bars."""
    working_trade = copy.deepcopy(trade)
    duration = int(TIMEFRAME_SECONDS[timeframe])
    events_seen = 0

    for candle in candles:
        result = _evaluate_trade_candle(working_trade, candle)
        if result["status"] == "conflict":
            return {
                "status": "conflict",
                "trade": working_trade,
                "candle": candle,
                "reason": result.get("reason", "LOWER_TIMEFRAME_COLLISION"),
            }
        if result["status"] == "closed":
            return {
                "status": "closed",
                "trade": working_trade,
                "candle": candle,
                "result": result["result"],
                "exit_price": result["exit_price"],
                "exit_reason": f"{result['exit_reason']}_RESOLVED_ON_{timeframe}",
                "end_time": int(candle["time"]) + duration,
            }
        if result["status"] == "updated":
            events_seen += 1

    return {
        "status": "updated" if events_seen else "no_event",
        "trade": working_trade,
    }


def _copy_protection_state(source: Mapping[str, Any], target: Dict[str, Any]) -> None:
    """Copy only mutable protection fields from a resolved lower-timeframe path."""
    for field_name in (
        "sl",
        "protected",
        "protected_at",
        "sl_before_protection",
        "sl_after_protection",
    ):
        target[field_name] = source.get(field_name)


def _lower_timeframe_exit_resolution(
    runtime: RuntimeContext,
    trade: Dict[str, Any],
    parent_candle: Dict[str, Any],
    parent_timeframe: str,
) -> Dict[str, Any]:
    """Resolve an ambiguous parent-bar path with complete M5 and then M1 data."""
    parent_duration = TIMEFRAME_SECONDS.get(parent_timeframe)
    if parent_duration is None:
        return {"status": "ambiguous", "reason": "UNSUPPORTED_PARENT_TIMEFRAME"}

    parent_start = int(parent_candle["time"])
    parent_end = parent_start + int(parent_duration)

    last_conflict: Optional[Dict[str, Any]] = None

    for lower_timeframe in LOWER_TIMEFRAME_PRIORITY:
        lower_duration = TIMEFRAME_SECONDS.get(lower_timeframe)
        if lower_duration is None or lower_duration >= parent_duration:
            continue

        lower_candles = _complete_lower_timeframe_candles(
            runtime,
            lower_timeframe,
            parent_start,
            parent_end,
        )
        if lower_candles is None:
            continue

        resolution = _process_lower_timeframe_path(
            trade,
            lower_candles,
            lower_timeframe,
        )
        if resolution["status"] == "conflict":
            conflict_candle = resolution.get("candle", {})
            conflict_time = _safe_timestamp(conflict_candle.get("time"))
            last_conflict = {
                "status": "ambiguous",
                "reason": resolution.get("reason", "LOWER_TIMEFRAME_COLLISION"),
                "end_time": (
                    conflict_time + int(lower_duration)
                    if conflict_time is not None
                    else parent_end
                ),
            }
            continue
        if resolution["status"] in {"closed", "updated"}:
            resolution["timeframe"] = lower_timeframe
            return resolution

    if last_conflict is not None:
        return last_conflict

    return {
        "status": "ambiguous",
        "reason": "SL_AND_TP_ORDER_UNRESOLVED",
        "end_time": parent_end,
    }


def update_open_trade(
    runtime: RuntimeContext,
    candle: Dict[str, Any],
    *,
    timeframe: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Update the active AI trade using only the supplied completed candle."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")

    trade = _active_ai_trade(runtime)
    legacy_storage = False
    if trade is None and _ai_trade_records(runtime) is None:
        trade = runtime.current_session.open_trade
        legacy_storage = trade is not None
    if trade is None:
        return None

    normalized_candle = _validate_candle(candle)
    if normalized_candle is None:
        raise ValueError("Invalid OHLC candle supplied to update_open_trade().")
    active_timeframe = timeframe or runtime.active_timeframe
    if active_timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe: {active_timeframe}")

    candle_start = int(normalized_candle["time"])
    candle_duration = int(TIMEFRAME_SECONDS[active_timeframe])
    candle_end = candle_start + candle_duration
    entry_time = _safe_timestamp(trade.get("entry_time", trade.get("opened_at")))
    if entry_time is not None and candle_end <= entry_time:
        return None
    if entry_time is not None and candle_start < entry_time:
        return None

    evaluated = _evaluate_trade_candle(trade, normalized_candle)
    if evaluated["status"] == "invalid":
        raise ValueError("The active AI trade has invalid direction, SL or TP.")
    if evaluated["status"] in {"no_event", "updated"}:
        if evaluated["status"] == "updated" and not legacy_storage:
            _store_runtime_ai_trade(runtime, trade)
        return None
    if evaluated["status"] == "closed":
        return close_trade(
            runtime,
            evaluated["result"],
            evaluated["exit_price"],
            evaluated["exit_reason"],
            end_time=candle_end,
            geometry_end_time=candle_start,
        )

    resolution = _lower_timeframe_exit_resolution(runtime, trade, normalized_candle, active_timeframe)
    if resolution["status"] == "closed":
        return close_trade(
            runtime,
            resolution["result"],
            resolution["exit_price"],
            resolution["exit_reason"],
            end_time=int(resolution["end_time"]),
            geometry_end_time=(
                _safe_timestamp(resolution.get("candle", {}).get("time"))
                if isinstance(resolution.get("candle"), Mapping)
                else None
            ),
        )
    if resolution["status"] == "updated":
        _copy_protection_state(resolution["trade"], trade)
        if not legacy_storage:
            _store_runtime_ai_trade(runtime, trade)
        return None

    ambiguous_exit = safe_float(trade.get("sl"))
    if ambiguous_exit is None:
        ambiguous_exit = safe_float(trade.get("entry"))
    if ambiguous_exit is None:
        ambiguous_exit = normalized_candle["close"]
    return close_trade(
        runtime,
        "AMBIGUOUS",
        ambiguous_exit,
        resolution.get("reason", "SL_AND_TP_ORDER_UNRESOLVED"),
        end_time=int(resolution.get("end_time", candle_end)),
    )

def update_trade(
    runtime: RuntimeContext,
    candle: Dict[str, Any],
    *,
    timeframe: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Compatibility alias for update_open_trade()."""
    return update_open_trade(runtime, candle, timeframe=timeframe)


# ============================================================================
# TRADING CONTROLS AND DETAILS
# ============================================================================

def stop_trading(runtime: RuntimeContext) -> None:
    """Disable new virtual trades for one TradingBot runtime."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")
    runtime.current_session.trading_enabled = False


def enable_trading(runtime: RuntimeContext) -> None:
    """Enable new virtual trades for one TradingBot runtime."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")
    runtime.current_session.trading_enabled = True


def get_trade_detail(
    runtime: RuntimeContext,
    id: int,
) -> Optional[Dict[str, Any]]:
    """Return one AI trade from TESTING, with a legacy-session fallback."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")
    try:
        requested_id = int(id)
    except (TypeError, ValueError, OverflowError):
        return None

    records = _ai_trade_records(runtime)
    if records is not None:
        for trade in records:
            if isinstance(trade, Mapping) and str(trade.get("id")) == str(requested_id):
                return copy.deepcopy(dict(trade))
        return None

    session = runtime.current_session
    for trade in session.trade_history:
        if int(trade.get("id", -1)) == requested_id:
            return copy.deepcopy(trade)
    if session.open_trade is not None and int(session.open_trade.get("id", -1)) == requested_id:
        return copy.deepcopy(session.open_trade)
    return None

# ============================================================================
# TESTING STEP
# ============================================================================

def step_testing(
    runtime: RuntimeContext,
    *,
    ai_api: Any = None,
    config: Optional[TradingConfig] = None,
    model_filename: Optional[str] = None,
    model_version_id: Optional[str] = None,
    require_approved: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Advance one chart candle and execute an autonomous model decision."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")
    if config is not None and not isinstance(config, TradingConfig):
        raise TypeError("config must be a TradingConfig instance.")

    session: TradingSessionState = runtime.current_session
    testing_state = _testing_state(runtime)
    status = str(getattr(testing_state, "analysis_status", "")).strip().lower() if testing_state else ""
    if status in {"paused", "completed", "error", "cancelled"}:
        return None

    candles = runtime.get_chart_data()
    if not candles:
        return None

    if testing_state is not None and status == "running":
        state_index = safe_float(getattr(testing_state, "current_index", 0))
        if state_index is not None and int(state_index) != session.current_index:
            session.current_index = max(0, int(state_index))

    if session.current_index >= len(candles) - 1:
        if testing_state is not None:
            updater = getattr(runtime, "update_testing_progress", None)
            if callable(updater):
                updater(current_index=len(candles) - 1, total_candles=len(candles))
        return None

    session.current_index += 1
    candle = candles[session.current_index]
    timeframe_duration = TIMEFRAME_SECONDS.get(runtime.active_timeframe)
    candle_start = _candle_time(candle)
    if timeframe_duration is None or candle_start is None:
        session.blocked_trades += 1
        return None
    decision_time = int(candle_start) + int(timeframe_duration)

    if testing_state is not None:
        updater = getattr(runtime, "update_testing_progress", None)
        if callable(updater):
            updater(current_index=session.current_index, total_candles=len(candles))
        else:
            testing_state.update_progress(current_index=session.current_index, total_candles=len(candles))

    closed_trade = update_open_trade(runtime, candle, timeframe=runtime.active_timeframe)
    if closed_trade is not None:
        return closed_trade
    if _active_ai_trade(runtime) is not None:
        return None
    if not session.trading_enabled:
        return None
    if session.current_index >= len(candles) - 1:
        return None

    selected_filename = model_filename
    if selected_filename is None and testing_state is not None:
        selected_filename = getattr(testing_state, "selected_model_filename", None)
        if not selected_filename:
            selected_filename = getattr(testing_state, "selected_model", None)
    if status == "running" and not selected_filename:
        raise ValueError("Select one model in TESTING before running the AI backtest.")

    if runtime.ai_market_candles is None:
        session.blocked_trades += 1
        return None

    visible_candles = candles[: session.current_index + 1]
    trade_config = config or TradingConfig()
    strategy_kwargs: Dict[str, Any] = {
        "ai_api": ai_api,
        "confidence_threshold": trade_config.min_setup_probability,
        "model_filename": selected_filename,
        "model_version_id": model_version_id,
        "require_approved": require_approved,
    }
    strategy_kwargs = {key: value for key, value in strategy_kwargs.items() if value is not None}
    strategy_result = evaluate_strategy(runtime, visible_candles, **strategy_kwargs)
    if not isinstance(strategy_result, Mapping):
        session.blocked_trades += 1
        return None

    prediction_value = strategy_result.get("prediction")
    prediction = dict(prediction_value) if isinstance(prediction_value, Mapping) else None
    action_value = strategy_result.get("action")
    if action_value is None and prediction is not None:
        action_value = prediction.get("action")
    action = str(action_value or "NO_TRADE").strip().upper()

    if prediction is not None:
        prediction.setdefault("decision_time", decision_time)
        prediction.setdefault("predicted_at", decision_time)
        feature_as_of = _safe_timestamp(prediction.get("feature_as_of_time", decision_time))
        reported_decision = _safe_timestamp(prediction.get("decision_time"))
        if reported_decision != decision_time or feature_as_of is None or feature_as_of > decision_time:
            session.blocked_trades += 1
            LOGGER.error("Rejected model decision with invalid point-in-time metadata.")
            return None

        if testing_state is not None:
            recorder = getattr(testing_state, "record_prediction", None)
            if callable(recorder):
                try:
                    recorder(prediction)
                except (TypeError, ValueError):
                    session.blocked_trades += 1
                    LOGGER.exception("Could not record the chronological AI prediction.")
                    return None
    else:
        feature_as_of = None

    if action == "NO_TRADE":
        return None
    if action not in {"BUY", "SELL"} or prediction is None:
        session.blocked_trades += 1
        LOGGER.error("Rejected an AI trade decision with an invalid BUY/SELL action or missing prediction.")
        return None

    prediction_action = str(
        prediction.get("action", prediction.get("predicted_action", action))
    ).strip().upper()
    if prediction_action != action:
        session.blocked_trades += 1
        LOGGER.error("The strategy action does not match the model prediction action.")
        return None

    confidence = _normalize_probability(
        strategy_result.get("confidence", prediction.get("confidence", prediction.get("setup_probability")))
    )
    if confidence is None or confidence < trade_config.min_setup_probability:
        session.blocked_trades += 1
        return None
    if (
        session.current_index - session.last_model_entry_index
        < trade_config.model_testing_cooldown
    ):
        session.blocked_trades += 1
        return None

    entry_price = safe_float(strategy_result.get("entry", prediction.get("entry", prediction.get("entry_price"))))
    sl_price = safe_float(strategy_result.get("stop_loss", prediction.get("stop_loss", prediction.get("sl"))))
    tp_price = safe_float(strategy_result.get("take_profit", prediction.get("take_profit", prediction.get("tp"))))
    if entry_price is None or sl_price is None or tp_price is None:
        session.blocked_trades += 1
        return None
    if action == "BUY" and not sl_price < entry_price < tp_price:
        session.blocked_trades += 1
        return None
    if action == "SELL" and not tp_price < entry_price < sl_price:
        session.blocked_trades += 1
        return None

    model_filename_value = strategy_result.get("model_filename") or prediction.get("model_filename") or selected_filename
    model_filename_value = _normalize_model_filename(model_filename_value)
    if model_filename_value is None:
        session.blocked_trades += 1
        LOGGER.error("The model decision did not identify a safe .pth filename.")
        return None
    if selected_filename and model_filename_value != _normalize_model_filename(selected_filename):
        session.blocked_trades += 1
        LOGGER.error("The prediction model does not match the selected TESTING model.")
        return None

    current_price = safe_float(strategy_result.get("current_price", prediction.get("reference_price")))
    atr = safe_float(strategy_result.get("atr", prediction.get("atr")))
    if current_price is None or current_price <= 0.0 or atr is None or atr <= 0.0:
        session.blocked_trades += 1
        return None

    model_probabilities = strategy_result.get("action_probabilities", prediction.get("action_probabilities", {}))
    normalized_probabilities = _normalize_action_probabilities(model_probabilities)
    if normalized_probabilities is None:
        session.blocked_trades += 1
        LOGGER.error("Rejected an AI trade decision without a valid BUY/SELL probability distribution.")
        return None
    if max(normalized_probabilities, key=normalized_probabilities.get) != action:
        session.blocked_trades += 1
        LOGGER.error("Rejected an AI trade decision that disagrees with its BUY/SELL probabilities.")
        return None
    if not math.isclose(
        confidence,
        max(normalized_probabilities.values()),
        rel_tol=1e-4,
        abs_tol=1e-4,
    ):
        session.blocked_trades += 1
        LOGGER.error("Rejected an AI trade decision whose confidence does not match its BUY/SELL probabilities.")
        return None
    model_probabilities = normalized_probabilities
    model_version_id_value = strategy_result.get("model_version_id") or prediction.get("model_version_id")
    setup = {
        "direction": action,
        "action": action,
        "pattern": "AUTONOMOUS AI MODEL",
        "reason": strategy_result.get("reason", "Autonomous model trade decision"),
        "entry": entry_price,
        "entry_price": entry_price,
        "sl": sl_price,
        "stop_loss": sl_price,
        "tp": tp_price,
        "take_profit": tp_price,
        "confidence": confidence,
        "setup_probability": confidence,
        "setup_quality_probability": confidence,
        "model_probabilities": copy.deepcopy(dict(model_probabilities)),
        "action_probabilities": copy.deepcopy(dict(model_probabilities)),
        "decision_time": decision_time,
        "predicted_at": _safe_timestamp(prediction.get("predicted_at", decision_time)),
        "feature_as_of_time": feature_as_of,
        "reference_price": current_price,
        "atr": atr,
        "setup_timeframe": runtime.active_timeframe,
        "entry_timeframe": runtime.active_timeframe,
        "model_symbol": runtime.market,
        "market": runtime.market,
        "model_timeframe": runtime.active_timeframe,
        "model_filename": model_filename_value,
        "model_version_id": model_version_id_value,
        "price_offsets_atr": copy.deepcopy(prediction.get("price_offsets_atr", {})),
        "prediction": copy.deepcopy(prediction),
        "predicted_probability_at_entry": _prediction_probability({"prediction": prediction}),
        "linked_pattern_ids": prediction.get("linked_pattern_ids", []),
        "pattern_id": prediction.get("pattern_id"),
        "target_schema": prediction.get("target_schema"),
        "breakout_time": candle_start,
        "geometry_entry_time": candle_start,
        "breakout_price": current_price,
        "breakout_index": session.current_index,
        "breakout_candle": copy.deepcopy(candle),
        "low1": {"time": decision_time, "price": safe_float(candle.get("low"))} if action == "BUY" else None,
        "low2": {"time": decision_time, "price": safe_float(candle.get("low"))} if action == "BUY" else None,
        "high1": {"time": decision_time, "price": safe_float(candle.get("high"))} if action == "SELL" else None,
        "high2": {"time": decision_time, "price": safe_float(candle.get("high"))} if action == "SELL" else None,
    }

    opened_trade = open_trade_position(
        runtime,
        action,
        entry_price,
        setup,
        opened_at=decision_time,
        config=trade_config,
    )
    if opened_trade is None:
        session.blocked_trades += 1
        return None

    session.last_model_entry_index = session.current_index
    return copy.deepcopy(opened_trade)

# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "TradingConfig",
    "safe_float",
    "open_trade_position",
    "close_trade",
    "update_open_trade",
    "update_trade",
    "stop_trading",
    "enable_trading",
    "get_trade_detail",
    "get_ai_trades",
    "get_active_ai_trade",
    "step_testing",
]
