
# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import copy
import hashlib
import json
import math

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from fastapi import WebSocket


# ============================================================================
# CONFIGURATION IMPORTS
# ============================================================================

if __package__:
    from .config import (
        CHART_SERVICE,
        DEFAULT_PROBABILITY_THRESHOLD,
        LEVEL_RECALC_INTERVAL,
        LOGGER,
        MANUAL_RISK_PERCENT,
        STARTING_BALANCE,
    )
else:
    from config import (
        CHART_SERVICE,
        DEFAULT_PROBABILITY_THRESHOLD,
        LEVEL_RECALC_INTERVAL,
        LOGGER,
        MANUAL_RISK_PERCENT,
        STARTING_BALANCE,
    )


# ============================================================================
# RUNTIME IMPORTS
# ============================================================================

if __package__:
    from .runtime import RuntimeContext
else:
    from runtime import RuntimeContext


# ============================================================================
# INTERNAL MODULE IMPORTS
# ============================================================================

if __package__:
    from . import models as model_service
    from . import setups as setup_storage
    from . import strategy as strategy_engine

else:
    import models as model_service
    import setups as setup_storage
    import strategy as strategy_engine


# ============================================================================
# WEBSOCKET IMPORTS
# ============================================================================

if __package__:
    from .webmode import disconnect_customer_connection
else:
    from webmode import disconnect_customer_connection


# ============================================================================
# JSON SERIALIZATION HELPERS
# ============================================================================

def _json_default(value: Any) -> Any:
    """Convert common Python and NumPy values into JSON-safe values."""

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, set):
        return list(value)

    if hasattr(value, "tolist") and callable(value.tolist):
        return value.tolist()

    if hasattr(value, "item") and callable(value.item):
        return value.item()

    if hasattr(value, "as_dict") and callable(value.as_dict):
        return value.as_dict()

    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable."
    )


def _json_dumps(data: Dict[str, Any]) -> str:
    return json.dumps(
        data,
        default=_json_default,
        ensure_ascii=False,
    )


# ============================================================================
# ACTIVE MODEL RESOLUTION
# ============================================================================

def _active_model_filename(
    runtime: RuntimeContext,
) -> Optional[str]:
    """Return the model currently selected for AI chart testing, if any."""

    testing_state = getattr(
        runtime,
        "testing_analysis",
        None,
    )

    selected = None

    if testing_state is not None:
        selected = getattr(
            testing_state,
            "selected_model_filename",
            None,
        )

        if not selected:
            selected = getattr(
                testing_state,
                "selected_model",
                None,
            )

    if selected:
        try:
            filename = Path(str(selected)).name

            if (
                filename == str(selected)
                and filename.lower().endswith(".pth")
            ):
                return filename

        except Exception:
            pass

    checkpoint = runtime.ai_checkpoint

    if not isinstance(checkpoint, dict):
        return None

    for field_name in (
        "model_path",
        "loaded_from",
        "model_filename",
    ):
        raw_value = checkpoint.get(field_name)

        if raw_value is None:
            continue

        filename = (
            str(raw_value)
            .strip()
            .replace("\\", "/")
            .rsplit("/", 1)[-1]
        )

        if (
            filename
            and Path(filename).suffix.lower() == ".pth"
        ):
            return filename

    return None


# ============================================================================
# STRATEGY DECISION CACHE
# ============================================================================

def _invalidate_strategy_cache(
    runtime: RuntimeContext,
) -> None:
    """Invalidate the cached decision after any input or model change."""

    for session in runtime.timeframe_sessions.values():
        session.__dict__.pop(
            "_spectline_strategy_cache_key",
            None,
        )

        session.__dict__.pop(
            "_spectline_strategy_cache_value",
            None,
        )


def _strategy_cache_key(
    runtime: RuntimeContext,
    visible: Sequence[Dict[str, Any]],
) -> str:
    """Build a stable key from the latest closed candle, candidate and model."""

    latest = visible[-1] if visible else {}

    candidate = runtime.get_pending_setup()

    payload = {
        "identity": runtime.identity.as_dict(),
        "timeframe": runtime.active_timeframe,
        "latest_candle": latest,
        "candidate": candidate,
        "model_version_id": runtime.ai_model_version,
        "scaler_version_id": runtime.ai_scaler_version,
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
        ensure_ascii=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def _evaluate_strategy_cached(
    runtime: RuntimeContext,
    visible: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate a strategy once per unchanged candle, candidate and model version."""

    session = runtime.current_session

    cache_key = _strategy_cache_key(
        runtime,
        visible,
    )

    previous_key = session.__dict__.get(
        "_spectline_strategy_cache_key"
    )

    previous_value = session.__dict__.get(
        "_spectline_strategy_cache_value"
    )

    if (
        previous_key == cache_key
        and isinstance(previous_value, dict)
    ):
        return copy.deepcopy(previous_value)

    decision = strategy_engine.evaluate_strategy(
        runtime,
        visible,
        ai_api=model_service.ai,
        level_recalc_interval=LEVEL_RECALC_INTERVAL,
        probability_threshold=DEFAULT_PROBABILITY_THRESHOLD,
        persist_prediction=True,
    )

    if not isinstance(decision, dict):
        raise TypeError(
            "The strategy engine returned an invalid decision."
        )

    prediction = decision.get("prediction")

    if isinstance(prediction, dict):
        try:
            prediction_time = prediction.get("predicted_at")

            if (
                prediction_time is not None
                and (
                    session.last_prediction_time is None
                    or int(prediction_time) > int(session.last_prediction_time)
                )
            ):
                session.record_prediction(prediction)

        except (TypeError, ValueError):
            LOGGER.warning(
                "A strategy prediction could not be attached "
                "to the runtime history."
            )

    session.__dict__["_spectline_strategy_cache_key"] = cache_key

    session.__dict__["_spectline_strategy_cache_value"] = (
        copy.deepcopy(decision)
    )

    return decision


# ============================================================================
# STARTUP SNAPSHOT
# ============================================================================

def startup_snapshot(
    runtime: RuntimeContext,
) -> Dict[str, Any]:

    session = runtime.current_session

    return {
        "ready": False,
        "loading": True,
        "startup_stage": runtime.startup_stage,
        "startup_progress": runtime.startup_progress,
        "startup_message": runtime.startup_message,
        "training_progress": runtime.training_progress,
        "training_stage": runtime.training_stage,
        "training_message": runtime.training_message,
        "update_data_status": runtime.update_data_status,
        "update_data_result": copy.deepcopy(runtime.update_data_result),
        "update_data_request_id": runtime.update_data_request_id,
        "mt5_connected": CHART_SERVICE.mt5_connected,
        "symbol": runtime.market,
        "timeframe": runtime.active_timeframe,
        "session_id": runtime.session_id,
        "candles_loaded": len(runtime.get_chart_data()),
        "analysis_status": session.analysis_status,
        "analysis_phase": session.analysis_phase,
        "model_available": session.model_available,
        "model_info": session.model_info,
        "last_training_info": session.last_training_info,
        "last_evaluation_info": getattr(
            session,
            "last_evaluation_info",
            {},
        ),
        "last_historical_test_info": getattr(
            session,
            "last_historical_test_info",
            {},
        ),
        "active_model_version": runtime.ai_model_version,
        "model_status": runtime.ai_status,
    }


# ============================================================================
# AI TRADE RESULT FILTERS
# ============================================================================

_AI_OPEN_STATES = frozenset({"OPEN", "ACTIVE", "PENDING", "IN_PROGRESS"})
_AI_NON_TP_SL_OUTCOMES = frozenset({"OPEN", "ACTIVE", "PENDING", "BE", "BREAKEVEN", "AMBIGUOUS"})
_AI_TP_SL_OUTCOMES = frozenset({"TP", "SL", "PROTECTED_SL"})
_AI_CLOSED_STATES = frozenset({"CLOSED", "COMPLETED", "FINISHED", "TP", "SL", "WIN", "LOSS"})


def _has_completion_marker(trade: Dict[str, Any]) -> bool:
    """Return whether the trade contains an explicit terminal-state marker."""

    status = str(trade.get("status", "")).strip().upper()
    if status in _AI_CLOSED_STATES:
        return True

    for field_name in ("end_time", "exit_time", "closed_at", "exit_price", "exit"):
        value = trade.get(field_name)
        if value is not None and value != "":
            return True

    geometry = trade.get("trade_geometry")
    if isinstance(geometry, dict):
        value = geometry.get("end_time")
        if value is not None and value != "":
            return True

    return False


def _completed_ai_trade_result(trade: Dict[str, Any]) -> Optional[str]:
    """Return WIN or LOSS only for an explicitly completed TP/SL trade."""

    if not isinstance(trade, dict):
        return None

    status = str(trade.get("status", "")).strip().upper()
    result = str(trade.get("result", "")).strip().upper()
    outcome = str(trade.get("actual_outcome", "")).strip().upper()

    if (
        status in _AI_OPEN_STATES
        or result in _AI_NON_TP_SL_OUTCOMES
        or outcome in _AI_NON_TP_SL_OUTCOMES
    ):
        return None

    exit_reason = str(trade.get("exit_reason", "")).strip().upper()
    reason_tokens = {
        token
        for token in exit_reason.replace("-", "_").replace("/", "_").split("_")
        if token
    }

    has_tp_sl_exit = (
        outcome in _AI_TP_SL_OUTCOMES
        or result in {"TP", "SL"}
        or status in {"TP", "SL"}
        or bool(reason_tokens.intersection({"TP", "SL"}))
        or "PROTECTED_SL" in exit_reason
    )

    if not has_tp_sl_exit or not _has_completion_marker(trade):
        return None

    if result in {"WIN", "LOSS"}:
        return result

    if outcome == "TP" or result == "TP" or status == "TP" or "TP" in reason_tokens:
        return "WIN"

    if outcome == "SL" or result == "SL" or status == "SL" or "SL" in reason_tokens:
        return "LOSS"

    if outcome == "PROTECTED_SL" or "PROTECTED_SL" in exit_reason:
        try:
            realized_r = float(trade.get("realized_r"))
        except (TypeError, ValueError, OverflowError):
            return None

        if not math.isfinite(realized_r) or math.isclose(realized_r, 0.0, abs_tol=1e-12):
            return None

        return "WIN" if realized_r > 0.0 else "LOSS"

    return None


def _filter_completed_ai_trades(
    trades: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Keep only completed TP/SL trades for AI chart and result payloads."""

    completed: List[Dict[str, Any]] = []

    for trade in trades:
        if not isinstance(trade, dict):
            continue

        outcome = _completed_ai_trade_result(trade)
        if outcome is None:
            continue

        item = copy.deepcopy(trade)
        item["result"] = outcome
        completed.append(item)

    return completed


# ============================================================================
# AI RESULT SUMMARY
# ============================================================================

def _build_ai_result_summary(
    runtime: RuntimeContext,
    *,
    trades_override: Optional[Sequence[Dict[str, Any]]] = None,
    allow_cached_results: bool = True,
) -> Dict[str, Any]:
    """Build result-bar values from one selected model/run using realized R multiples."""

    state = runtime.testing_analysis

    if trades_override is not None:
        trades = copy.deepcopy(list(trades_override))

    else:
        trades = copy.deepcopy(state.current_trades)

        if (
            not trades
            and allow_cached_results
            and isinstance(state.results, dict)
        ):
            cached_model = state.results.get("model_filename")
            cached_run_id = state.results.get("run_id")

            cache_matches = (
                cached_model == state.selected_model_filename
                and (
                    state.run_id is None
                    or cached_run_id == state.run_id
                )
            )

            if cache_matches:
                stored = state.results.get("trades")

                if isinstance(stored, list):
                    trades = copy.deepcopy(stored)

    trades = _filter_completed_ai_trades(trades)

    balance = float(STARTING_BALANCE)
    peak = balance
    max_drawdown = 0.0

    gross_profit = 0.0
    gross_loss = 0.0

    wins = losses = 0
    invalid = 0

    expectancy_values: List[float] = []
    summaries: List[Dict[str, Any]] = []

    risk_fraction = MANUAL_RISK_PERCENT / 100.0

    for trade in trades:

        item = copy.deepcopy(trade)
        result = _completed_ai_trade_result(item)

        if result is None:
            continue

        item["result"] = result

        realized_r = item.get("realized_r")

        try:
            realized_r_value = (
                float(realized_r)
                if realized_r is not None
                else None
            )

        except (TypeError, ValueError, OverflowError):
            realized_r_value = None

        if (
            realized_r_value is not None
            and not math.isfinite(realized_r_value)
        ):
            realized_r_value = None

        pnl = 0.0

        if result == "WIN":
            wins += 1
        else:
            losses += 1

        if realized_r_value is None:
            invalid += 1
        else:
            risk_amount = max(balance, 0.0) * risk_fraction
            pnl = risk_amount * realized_r_value
            balance += pnl
            expectancy_values.append(realized_r_value)

            if realized_r_value > 1e-12:
                gross_profit += pnl
            elif realized_r_value < -1e-12:
                gross_loss += abs(pnl)

            peak = max(peak, balance)

            if peak > 0:
                max_drawdown = max(
                    max_drawdown,
                    (peak - balance) / peak * 100.0,
                )

        item["pnl"] = pnl
        summaries.append(item)

    resolved = wins + losses

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else (
            None
            if gross_profit <= 0
            else None
        )
    )

    expectancy_r = (
        sum(expectancy_values) / len(expectancy_values)
        if expectancy_values
        else 0.0
    )

    total_return = (
        (balance - STARTING_BALANCE) / STARTING_BALANCE * 100.0
        if STARTING_BALANCE
        else 0.0
    )

    return {
        "symbol": runtime.market,
        "timeframe": runtime.active_timeframe,
        "model_filename": state.selected_model_filename,
        "model_version": state.model_version,
        "run_id": state.run_id,
        "starting_balance": STARTING_BALANCE,
        "final_balance": balance,
        "total_return": total_return,
        "trades": summaries,
        "winning_trades": wins,
        "losing_trades": losses,
        "breakeven_trades": 0,
        "ambiguous_trades": 0,
        "open_trades": 0,
        "invalid_trades": invalid,
        "winning_percentage": (
            wins / resolved * 100.0
            if resolved
            else 0.0
        ),
        "losing_percentage": (
            losses / resolved * 100.0
            if resolved
            else 0.0
        ),
        "profit_factor": profit_factor,
        "expectancy_r": expectancy_r,
        "maximum_drawdown_percent": max_drawdown,
        "prediction_count": state.prediction_count,
        "processed_candles": state.processed_candles,
        "total_candles": state.total_candles,
        "assumptions": {
            "risk_percent_per_trade": MANUAL_RISK_PERCENT,
            "pnl_basis": "fixed_fractional_risk_from_realized_R",
            "execution_costs_included": False,
            "entry_fill_assumption": "MODEL_PREDICTED_ENTRY_AT_DECISION_TIME",
        },
    }


# ============================================================================
# MAIN FRONTEND SNAPSHOT
# ============================================================================

def snapshot(
    runtime: RuntimeContext,
) -> Dict[str, Any]:
    """Build the frontend snapshot while keeping MANUAL and AI data independent."""

    session = runtime.current_session

    candles = runtime.get_chart_data()

    visible = candles[:session.current_index + 1]

    manual = runtime.manual_analysis
    testing = runtime.testing_analysis

    manual_results = (
        copy.deepcopy(manual.results)
        if isinstance(manual.results, dict)
        else {}
    )

    testing_results = (
        copy.deepcopy(testing.results)
        if isinstance(testing.results, dict)
        else {}
    )

    display_source = str(
        getattr(runtime, "trade_display_source", "ai")
    ).lower()

    if display_source not in {"manual", "ai"}:
        display_source = "ai"

    testing_is_running = (
        str(testing.analysis_status).lower() == "running"
    )

    manual_is_active = (
        str(manual.analysis_status).lower()
        in {"manual_analysis", "running"}
    )

    if testing_is_running:
        analysis_status = testing.analysis_status
        analysis_started = testing.analysis_started
        analysis_completed = testing.analysis_completed
        analysis_phase = testing.analysis_phase
        manual_progress = 0

    elif manual.analysis_phase != "idle" and manual.analysis_started:
        analysis_status = manual.analysis_status
        analysis_started = manual.analysis_started
        analysis_completed = manual.analysis_completed
        analysis_phase = manual.analysis_phase
        manual_progress = manual.progress

    else:
        analysis_status = session.analysis_status
        analysis_started = session.analysis_started
        analysis_completed = session.analysis_completed
        analysis_phase = session.analysis_phase
        manual_progress = (
            manual.progress
            if manual_is_active
            else 0
        )

    # Load manual learning trades.

    learning_trades: List[Dict[str, Any]] = []

    try:
        learning_trades = setup_storage.get_trading_setups(
            runtime.identity
        )

    except Exception as error:
        LOGGER.warning(
            "Could not load manual setups for %s: %s",
            runtime.key,
            error,
        )

    # Resolve available and active AI models.

    testing_models = model_service._load_testing_models(runtime)

    active_model_filename = _active_model_filename(runtime)

    ai_trades: List[Dict[str, Any]] = []

    if active_model_filename is not None:

        current_model_trades = []

        for trade in testing.current_trades:

            if not isinstance(trade, dict):
                continue

            trade_model = str(
                trade.get("model_filename")
                or (trade.get("setup_snapshot") or {}).get(
                    "model_filename",
                    "",
                )
            ).strip()

            if trade_model and trade_model != active_model_filename:
                continue

            if (
                testing.run_id
                and trade.get("run_id") not in {None, testing.run_id}
            ):
                continue

            current_model_trades.append(
                copy.deepcopy(trade)
            )

        if current_model_trades:
            ai_trades = current_model_trades

        else:
            cached_result_matches = (
                testing_results.get("model_filename")
                == active_model_filename
                and testing_results.get("run_id") == testing.run_id
            )

            active_run_matches = (
                testing_is_running
                and testing.selected_model_filename == active_model_filename
            )

            effective_run_id = (
                testing.run_id
                if (
                    cached_result_matches
                    or active_run_matches
                )
                else None
            )

            try:
                ai_trades = setup_storage.load_ai_setups(
                    runtime.identity,
                    active_model_filename,
                    run_id=effective_run_id,
                )

            except Exception as error:
                LOGGER.warning(
                    "Could not load AI setups for %s / %s: %s",
                    runtime.key,
                    active_model_filename,
                    error,
                )

    # Restore matching cached testing results when necessary.

    cached_result_matches = (
        bool(active_model_filename)
        and testing_results.get("model_filename") == active_model_filename
        and testing_results.get("run_id") == testing.run_id
    )

    if (
        not ai_trades
        and cached_result_matches
        and not testing_is_running
    ):
        cached_trades = testing_results.get("trades")

        if isinstance(cached_trades, list):
            ai_trades = copy.deepcopy(cached_trades)

    ai_trades = _filter_completed_ai_trades(ai_trades)

    # Build AI performance results.

    ai_results = _build_ai_result_summary(
        runtime,
        trades_override=ai_trades,
        allow_cached_results=False,
    )

    cached_result_matches = (
        bool(active_model_filename)
        and testing_results.get("model_filename") == active_model_filename
        and testing_results.get("run_id") == testing.run_id
    )

    if cached_result_matches and not testing_is_running:
        calculated_fields = (
            "starting_balance",
            "final_balance",
            "total_return",
            "trades",
            "winning_trades",
            "losing_trades",
            "breakeven_trades",
            "ambiguous_trades",
            "open_trades",
            "invalid_trades",
            "winning_percentage",
            "losing_percentage",
            "profit_factor",
            "expectancy_r",
            "maximum_drawdown_percent",
        )
        calculated_values = {
            key: copy.deepcopy(ai_results[key])
            for key in calculated_fields
            if key in ai_results
        }
        ai_results.update(copy.deepcopy(testing_results))
        ai_results.update(calculated_values)

    ai_results["trades"] = copy.deepcopy(ai_trades)

    # Select the currently displayed trading source.

    if display_source == "manual":

        selected_results = manual_results
        results_source = "manual"

        selected_trades = (
            copy.deepcopy(manual_results.get("trades", []))
            if manual_results
            else []
        )

        selected_starting_balance = manual_results.get(
            "starting_balance",
            STARTING_BALANCE,
        )

        selected_final_balance = manual_results.get(
            "final_balance",
            STARTING_BALANCE,
        )

        selected_blocked_trades = session.blocked_trades

    else:

        selected_results = ai_results
        results_source = "testing"

        selected_trades = copy.deepcopy(
            ai_results.get("trades", ai_trades)
        )

        selected_starting_balance = ai_results.get(
            "starting_balance",
            STARTING_BALANCE,
        )

        selected_final_balance = ai_results.get(
            "final_balance",
            STARTING_BALANCE,
        )

        selected_blocked_trades = 0

    # Normalize balance values.

    try:
        selected_final_balance_value = float(
            selected_final_balance
        )

    except (TypeError, ValueError, OverflowError):
        selected_final_balance_value = float(STARTING_BALANCE)

    try:
        selected_starting_balance_value = float(
            selected_starting_balance
        )

    except (TypeError, ValueError, OverflowError):
        selected_starting_balance_value = float(STARTING_BALANCE)

    total_return = (
        (
            (
                selected_final_balance_value
                - selected_starting_balance_value
            )
            / selected_starting_balance_value
        ) * 100.0
        if selected_starting_balance_value
        else 0.0
    )

    # Evaluate the current trading strategy.

    decision = {
        "action": "NO_TRADE",
        "reason": "No chart data available.",
        "levels": session.major_levels,
        "model_available": session.model_available,
    }

    if testing_is_running:

        last_signal = (
            session.last_model_signal
            if isinstance(session.last_model_signal, dict)
            else None
        )

        if last_signal is not None:
            decision = {
                **copy.deepcopy(last_signal),
                "levels": session.major_levels,
                "model_available": session.model_available,
            }

        else:
            decision = {
                "action": "NO_TRADE",
                "reason": "AI historical replay is processing the chart.",
                "levels": session.major_levels,
                "model_available": session.model_available,
            }

    elif visible:

        try:
            decision = _evaluate_strategy_cached(
                runtime,
                visible,
            )

        except Exception as error:
            decision = {
                "action": "NO_TRADE",
                "reason": f"Strategy evaluation error: {error}",
                "levels": session.major_levels,
                "model_available": session.model_available,
            }

    # Build the common frontend payload.

    testing_payload = testing.as_dict()

    common = {
        "symbol": runtime.market,
        "timeframe": runtime.active_timeframe,
        "session_id": runtime.session_id,
        "mt5_connected": CHART_SERVICE.mt5_connected,
        "analysis_status": analysis_status,
        "analysis_started": analysis_started,
        "analysis_completed": analysis_completed,
        "analysis_phase": analysis_phase,
        "manual_analysis_progress": manual_progress,
        "testing_analysis_progress": testing.progress,
        "testing_progress": testing.progress,
        "training_progress": runtime.training_progress,
        "training_stage": runtime.training_stage,
        "training_message": runtime.training_message,
        "update_data_status": runtime.update_data_status,
        "update_data_result": copy.deepcopy(runtime.update_data_result),
        "update_data_request_id": runtime.update_data_request_id,
        "model_available": session.model_available,
        "model_info": session.model_info,
        "last_training_info": session.last_training_info,
        "last_evaluation_info": getattr(
            session,
            "last_evaluation_info",
            {},
        ),
        "last_historical_test_info": getattr(
            session,
            "last_historical_test_info",
            {},
        ),
        "active_model_version": runtime.ai_model_version,
        "model_status": runtime.ai_status,
        "pending_setup": runtime.get_pending_setup(),
        "learning_trades": learning_trades,
        "manual_trades": learning_trades,
        "ai_trades": ai_trades,
        "available_models": testing_models,
        "testing_models": testing_models,
        "active_model_filename": active_model_filename,
        "selected_model_filename": testing.selected_model_filename,
        "trade_display_source": display_source,
        "results_source": results_source,
        **testing_payload,
        "manual_analysis_results": manual_results,
        "testing_analysis_results": ai_results,
        "ai_analysis_results": ai_results,
        "startup_stage": (
            testing.message if testing_is_running else
            manual.startup_stage if manual_is_active else
            runtime.startup_stage
        ),
        "startup_progress": (
            testing.progress if testing_is_running else
            manual.startup_progress if manual_is_active else
            runtime.startup_progress
        ),
        "startup_message": (
            testing.message if testing_is_running else
            manual.startup_message if manual_is_active else
            runtime.startup_message
        ),
        "running": bool(
            session.running or testing_is_running
        ),
        "trading_enabled": session.trading_enabled,
        "blocked_trades": selected_blocked_trades,
        "invalid_trades": (
            selected_results.get("invalid_trades", 0)
            if isinstance(selected_results, dict)
            else 0
        ),
    }

    # Return an incomplete snapshot when chart data is unavailable.

    if not visible:
        return {
            **common,
            "ready": False,
            "loading": runtime.startup_progress < 100,
            "candles_loaded": len(candles),
            "strategy": decision,
            "levels": decision.get("levels", []),
            "trade": (
                None
                if display_source == "ai"
                else session.open_trade
            ),
            "trades": selected_trades,
            "balance": selected_final_balance_value,
            "equity": selected_final_balance_value,
            "starting_balance": selected_starting_balance_value,
            "final_balance": selected_final_balance_value,
            "total_return": total_return,
            "last_model_signal": session.last_model_signal,
        }

    # Build the complete chart snapshot.

    current = visible[-1]

    selected_trade = (
        None
        if display_source == "ai"
        else session.open_trade
    )

    return {
        **common,
        "ready": True,
        "loading": False,
        "candles_loaded": len(candles),
        "current_time": current.get("time"),
        "current_price": current.get("close"),
        "h1": candles,
        "line": [
            {
                "time": candle.get("time"),
                "value": candle.get("close"),
            }
            for candle in candles
        ],
        "levels": decision.get("levels", []),
        "strategy": decision,
        "trade": selected_trade,
        "trades": selected_trades,
        "balance": selected_final_balance_value,
        "equity": selected_final_balance_value,
        "starting_balance": selected_starting_balance_value,
        "final_balance": selected_final_balance_value,
        "total_return": total_return,
        "last_model_signal": session.last_model_signal,
    }


# ============================================================================
# WEBSOCKET SNAPSHOT COMMUNICATION
# ============================================================================

async def send_snapshot(
    websocket: WebSocket,
    runtime: RuntimeContext,
) -> None:

    await websocket.send_text(
        _json_dumps(snapshot(runtime))
    )


async def broadcast_snapshot(
    runtime: RuntimeContext,
) -> None:
    """Broadcast only to WebSocket clients attached to the supplied runtime."""

    payload = _json_dumps(
        snapshot(runtime)
    )

    dead_clients = []

    for websocket in runtime.get_websocket_clients():

        try:
            await websocket.send_text(payload)

        except Exception:
            dead_clients.append(websocket)

    for websocket in dead_clients:
        disconnect_customer_connection(
            websocket,
            runtime,
        )
