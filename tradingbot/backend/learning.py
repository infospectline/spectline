
# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import copy

from typing import Any, Dict, List, Optional, Tuple


# ============================================================================
# CONFIGURATION IMPORTS
# ============================================================================

if __package__:
    from .config import (
        CHART_SERVICE,
        LOGGER,
        MANUAL_RISK_PERCENT,
        STARTING_BALANCE,
    )
else:
    from config import (
        CHART_SERVICE,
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
# CHART IMPORTS
# ============================================================================

if __package__:
    from .chart import TIMEFRAME_SECONDS
else:
    from chart import TIMEFRAME_SECONDS


# ============================================================================
# IDENTITY IMPORTS
# ============================================================================

if __package__:
    from .identity import _learning_archive_lock
else:
    from identity import _learning_archive_lock


# ============================================================================
# INTERNAL MODULE IMPORTS
# ============================================================================

if __package__:
    from . import setups as setup_storage
    from .snapshots import (
        _invalidate_strategy_cache,
        _json_dumps,
        broadcast_snapshot,
        snapshot,
    )
else:
    import setups as setup_storage
    from snapshots import (
        _invalidate_strategy_cache,
        _json_dumps,
        broadcast_snapshot,
        snapshot,
    )


# ============================================================================
# MANUAL TRADE HIT DETECTION
# ============================================================================

def _manual_hit_flags(
    direction: str,
    candle: Dict[str, Any],
    sl: float,
    tp: float,
) -> Tuple[bool, bool]:

    if direction == "BUY":
        return (
            float(candle["low"]) <= sl,
            float(candle["high"]) >= tp,
        )

    return (
        float(candle["high"]) >= sl,
        float(candle["low"]) <= tp,
    )


# ============================================================================
# MANUAL TRADE COLLISION RESOLUTION
# ============================================================================

def _resolve_manual_collision(
    market: str,
    parent_candle: Dict[str, Any],
    parent_timeframe: str,
    direction: str,
    sl: float,
    tp: float,
    lower_cache: Dict[str, List[Dict[str, Any]]],
) -> Tuple[str, Optional[float], Optional[int], str]:
    """Resolve a same-candle TP/SL collision through M5 and then M1."""

    parent_start = int(parent_candle["time"])

    parent_duration = TIMEFRAME_SECONDS[parent_timeframe]

    parent_end = parent_start + parent_duration

    ambiguous_end_time = parent_end

    for lower_timeframe in ("M5", "M1"):

        lower_duration = TIMEFRAME_SECONDS[lower_timeframe]

        if lower_duration >= parent_duration:
            continue

        if lower_timeframe not in lower_cache:

            path = CHART_SERVICE.history_path(
                market,
                lower_timeframe,
            )

            lower_cache[lower_timeframe] = (
                CHART_SERVICE.load_local_history(path)
            )

        relevant = [
            candle
            for candle in lower_cache[lower_timeframe]
            if (
                parent_start <= int(candle["time"])
                and int(candle["time"]) + lower_duration <= parent_end
            )
        ]

        relevant.sort(
            key=lambda candle: int(candle["time"])
        )

        if not relevant:
            continue

        collision_on_this_timeframe = False

        collision_end_time: Optional[int] = None

        for candle in relevant:

            sl_hit, tp_hit = _manual_hit_flags(
                direction,
                candle,
                sl,
                tp,
            )

            if sl_hit and tp_hit:

                candle_end_time = (
                    int(candle["time"]) + lower_duration
                )

                if lower_timeframe == "M1":
                    return (
                        "AMBIGUOUS",
                        None,
                        candle_end_time,
                        "SL_AND_TP_SAME_M1_CANDLE",
                    )

                collision_on_this_timeframe = True

                collision_end_time = candle_end_time

                break

            if sl_hit:
                return (
                    "LOSS",
                    sl,
                    int(candle["time"]) + lower_duration,
                    f"SL_RESOLVED_ON_{lower_timeframe}",
                )

            if tp_hit:
                return (
                    "WIN",
                    tp,
                    int(candle["time"]) + lower_duration,
                    f"TP_RESOLVED_ON_{lower_timeframe}",
                )

        if collision_on_this_timeframe:
            ambiguous_end_time = collision_end_time or parent_end

            continue

        else:
            ambiguous_end_time = parent_end

    return (
        "AMBIGUOUS",
        None,
        ambiguous_end_time,
        "SL_TP_ORDER_UNRESOLVED",
    )


# ============================================================================
# MANUAL TRADE ANALYSIS
# ============================================================================

def _analyze_manual_setup(
    runtime: RuntimeContext,
    setup: Dict[str, Any],
    current_balance: float,
    lower_cache: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:

    raw_id = setup.get("id")

    if (
        isinstance(raw_id, bool)
        or not isinstance(raw_id, int)
        or raw_id <= 0
    ):
        return {
            "valid": False,
            "error": "Invalid or missing trade id.",
        }

    current_id = raw_id

    direction_raw = str(
        setup.get("direction", "")
    ).strip().upper()

    direction = {
        "LONG": "BUY",
        "SHORT": "SELL",
    }.get(direction_raw, direction_raw)

    if direction not in {"BUY", "SELL"}:
        return {
            "valid": False,
            "error": "Invalid direction.",
        }

    entry = setup_storage._manual_setup_value(
        setup,
        "entry",
        "entry",
    )

    sl = setup_storage._manual_setup_value(
        setup,
        "sl",
        "sl",
    )

    tp = setup_storage._manual_setup_value(
        setup,
        "tp",
        "tp",
    )

    geometry = setup.get("trade_geometry")

    entry_point = (
        geometry.get("entry")
        if isinstance(geometry, dict)
        else None
    )

    entry_time = None

    if isinstance(entry_point, dict):

        for field_name in (
            "time",
            "timestamp",
            "candle_time",
        ):

            entry_time = setup_storage._manual_parse_timestamp(
                entry_point.get(field_name)
            )

            if entry_time is not None:
                break

    if entry_time is None:
        entry_time = setup_storage._manual_setup_time(setup)

    if (
        entry is None
        or sl is None
        or tp is None
        or entry_time is None
    ):
        return {
            "valid": False,
            "error": "Missing entry, SL, TP or entry time.",
        }

    if direction == "BUY" and not (sl < entry < tp):
        return {
            "valid": False,
            "error": "Invalid BUY geometry.",
        }

    if direction == "SELL" and not (tp < entry < sl):
        return {
            "valid": False,
            "error": "Invalid SELL geometry.",
        }

    timeframe = str(
        setup.get(
            "entry_timeframe",
            runtime.active_timeframe,
        )
    ).strip().upper()

    if timeframe not in TIMEFRAME_SECONDS:
        timeframe = runtime.active_timeframe

    history_path = CHART_SERVICE.history_path(
        runtime.market,
        timeframe,
    )

    candles = CHART_SERVICE.load_local_history(
        history_path
    )

    if not candles:
        return {
            "valid": False,
            "error": (
                f"No chart data for {runtime.market} {timeframe}."
            ),
        }

    duration = TIMEFRAME_SECONDS[timeframe]

    start_index = next(
        (
            index
            for index, candle in enumerate(candles)
            if int(candle["time"]) >= int(entry_time)
        ),
        None,
    )

    if start_index is None:
        return {
            "valid": False,
            "error": "Entry time is outside chart history.",
        }

    entry_candle_time = int(
        candles[start_index]["time"]
    )

    risk_distance = abs(
        float(entry) - float(sl)
    )

    reward_distance = abs(
        float(tp) - float(entry)
    )

    if risk_distance <= 0:
        return {
            "valid": False,
            "error": "Invalid SL distance.",
        }

    reward_r_multiple = (
        reward_distance / risk_distance
    )

    risk_amount = (
        current_balance
        * (MANUAL_RISK_PERCENT / 100.0)
    )

    result = "OPEN"

    exit_price: Optional[float] = None

    exit_time: Optional[int] = None

    exit_reason = "END_OF_AVAILABLE_HISTORY"

    for candle in candles[start_index:]:

        sl_hit, tp_hit = _manual_hit_flags(
            direction,
            candle,
            float(sl),
            float(tp),
        )

        if sl_hit and tp_hit:

            (
                result,
                exit_price,
                exit_time,
                exit_reason,
            ) = _resolve_manual_collision(
                runtime.market,
                candle,
                timeframe,
                direction,
                float(sl),
                float(tp),
                lower_cache,
            )

            break

        if sl_hit:
            result = "LOSS"

            exit_price = float(sl)

            exit_time = int(candle["time"]) + duration

            exit_reason = "SL"

            break

        if tp_hit:
            result = "WIN"

            exit_price = float(tp)

            exit_time = int(candle["time"]) + duration

            exit_reason = "TP"

            break

    if result == "WIN":
        pnl = risk_amount * reward_r_multiple

    elif result == "LOSS":
        pnl = -risk_amount

    else:
        pnl = 0.0

    return {
        "valid": True,
        "id": current_id,
        "source": "MANUAL_ANALYSIS",
        "direction": direction,
        "entry": float(entry),
        "sl": float(sl),
        "tp": float(tp),
        "opened_at": entry_candle_time,
        "entry_candle_time": entry_candle_time,
        "exit": exit_price,
        "end_time": exit_time,
        "actual_outcome": (
            "TP" if result == "WIN"
            else "SL" if result == "LOSS"
            else "AMBIGUOUS" if result == "AMBIGUOUS"
            else None
        ),
        "result": result,
        "exit_reason": exit_reason,
        "risk_amount": risk_amount,
        "reward_r_multiple": reward_r_multiple,
        "pnl": pnl,
        "training_eligible": result in {"WIN", "LOSS"},
        "setup_snapshot": copy.deepcopy(setup),
    }


# ============================================================================
# MANUAL LEARNING ANALYSIS LOOP
# ============================================================================

async def manual_analysis_loop(
    runtime: RuntimeContext,
) -> None:
    """Analyze all saved manual Learning trades for one TradingBot."""

    manual = runtime.manual_analysis

    session = runtime.current_session

    try:

        setups = await asyncio.to_thread(
            setup_storage.load_learning_setups,
            runtime.identity,
        )

        if not setups:
            raise ValueError(
                "No manually saved Learning trades."
            )

        manual.analysis_status = "manual_analysis"

        manual.analysis_phase = "manual_analysis"

        manual.analysis_started = True

        manual.analysis_completed = False

        manual.progress = 0

        manual.results_source = "manual"

        manual.results = {}

        manual.startup_stage = "Manual analysis"

        manual.startup_progress = 70

        manual.startup_message = (
            f"Analyzing {len(setups)} Learning trades..."
        )

        results: List[Dict[str, Any]] = []

        invalid_trades = 0

        ambiguous_trades = 0

        open_trades = 0

        balance = STARTING_BALANCE

        lower_cache: Dict[str, List[Dict[str, Any]]] = {}

        total = max(len(setups), 1)

        for index, setup in enumerate(setups, start=1):

            analysis = await asyncio.to_thread(
                _analyze_manual_setup,
                runtime,
                setup,
                balance,
                lower_cache,
            )

            if not analysis.get("valid"):

                invalid_trades += 1

            else:

                analysis_id = int(analysis["id"])

                update_record = {
                    "id": analysis_id,
                    "entry_candle_time": int(
                        analysis["entry_candle_time"]
                    ),
                    "end_time": analysis["end_time"],
                    "actual_outcome": analysis["actual_outcome"],
                }

                async with _learning_archive_lock(runtime):

                    archived_setups = await asyncio.to_thread(
                        setup_storage.load_learning_setups,
                        runtime.identity,
                    )

                    setup_exists = any(
                        isinstance(item, dict)
                        and setup_storage._parse_setup_id(
                            item.get("id")
                        ) == analysis_id
                        for item in archived_setups
                    )

                    if not setup_exists:
                        raise RuntimeError(
                            f"Learning setup {analysis_id} no longer exists; "
                            "refusing to create a replacement record."
                        )

                    await asyncio.to_thread(
                        setup_storage.save_learning_setup,
                        runtime.identity,
                        update_record,
                    )

                results.append(analysis)

                if analysis["result"] == "WIN":
                    balance += float(analysis["pnl"])

                elif analysis["result"] == "LOSS":
                    balance += float(analysis["pnl"])

                elif analysis["result"] == "AMBIGUOUS":
                    ambiguous_trades += 1

                else:
                    open_trades += 1

            manual.progress = int(
                index / total * 100
            )

            manual.startup_progress = (
                70 + int(index / total * 30)
            )

            manual.startup_message = (
                f"Analyzed {index}/{total} Learning trades."
            )

            await broadcast_snapshot(runtime)

            await asyncio.sleep(0)

        wins = sum(
            1
            for trade in results
            if trade.get("result") == "WIN"
        )

        losses = sum(
            1
            for trade in results
            if trade.get("result") == "LOSS"
        )

        resolved = wins + losses

        total_return = (
            (
                (balance - STARTING_BALANCE)
                / STARTING_BALANCE
            ) * 100.0
            if STARTING_BALANCE
            else 0.0
        )

        manual.results = {
            "symbol": runtime.market,
            "timeframe": runtime.active_timeframe,
            "starting_balance": STARTING_BALANCE,
            "final_balance": balance,
            "total_return": total_return,
            "trades": results,
            "invalid_trades": invalid_trades,
            "ambiguous_trades": ambiguous_trades,
            "open_trades": open_trades,
            "winning_trades": wins,
            "losing_trades": losses,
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
        }

        manual.analysis_status = "completed"

        manual.analysis_phase = "manual_analysis_completed"

        manual.analysis_completed = True

        manual.progress = 100

        manual.startup_stage = "Manual analysis complete"

        manual.startup_progress = 100

        manual.startup_message = "MANUAL ANALYSIS complete."

    except asyncio.CancelledError:

        manual.analysis_status = "paused"

        manual.analysis_phase = "manual_analysis_paused"

        manual.analysis_completed = False

        manual.startup_message = "Manual analysis was cancelled."

        raise

    except Exception as error:

        manual.analysis_status = "error"

        manual.analysis_phase = "manual_analysis_error"

        manual.analysis_started = True

        manual.analysis_completed = False

        manual.startup_progress = 100

        manual.startup_message = str(error)

        LOGGER.exception(
            "Manual analysis failed for %s",
            runtime.key,
        )

    finally:
        await broadcast_snapshot(runtime)


# ============================================================================
# LEARNING TASK IMPORTS
# ============================================================================

def _get_task_helpers():
    """Load task helpers lazily to avoid circular imports."""

    if __package__:
        from .tasks import (
            _active_model_operation,
            _cancel_runtime_task,
            _send_operation_conflict,
        )
    else:
        from tasks import (
            _active_model_operation,
            _cancel_runtime_task,
            _send_operation_conflict,
        )

    return (
        _active_model_operation,
        _cancel_runtime_task,
        _send_operation_conflict,
    )


# ============================================================================
# LEARNING SAVE
# ============================================================================

async def handle_learning_save(
    websocket: Any,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> RuntimeContext:
    """Save one Learning trade for the current TradingBot identity."""

    active_model_operation, cancel_runtime_task, send_operation_conflict = (
        _get_task_helpers()
    )

    setup = message.get("setup")

    if not isinstance(setup, dict):
        raise ValueError(
            "Invalid learning setup data."
        )

    async with _learning_archive_lock(runtime):

        if active_model_operation(runtime) == "training":

            await send_operation_conflict(
                websocket,
                runtime,
                "learning_save",
            )

            return runtime

        await cancel_runtime_task(
            runtime,
            "manual_analysis",
        )

        saved_setup = await asyncio.to_thread(
            setup_storage.save_learning_setup,
            runtime.identity,
            setup,
        )

        runtime.manual_analysis.reset()

        _invalidate_strategy_cache(runtime)

    response = snapshot(runtime)

    response["learning_action"] = "saved"

    response["learning_setup"] = saved_setup

    response["learning_trades"] = await asyncio.to_thread(
        setup_storage.load_learning_setups,
        runtime.identity,
    )

    await websocket.send_text(
        _json_dumps(response)
    )

    return runtime


# ============================================================================
# LEARNING DELETE
# ============================================================================

async def handle_learning_delete(
    websocket: Any,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> RuntimeContext:
    """Delete one Learning trade belonging to the current identity."""

    active_model_operation, cancel_runtime_task, send_operation_conflict = (
        _get_task_helpers()
    )

    raw_id = message.get("id")

    try:

        if isinstance(raw_id, bool):
            raise ValueError

        id_value = int(raw_id)

        if id_value <= 0:
            raise ValueError

    except (TypeError, ValueError, OverflowError):
        raise ValueError("Invalid id.")

    async with _learning_archive_lock(runtime):

        if active_model_operation(runtime) == "training":

            await send_operation_conflict(
                websocket,
                runtime,
                "learning_delete",
            )

            return runtime

        await cancel_runtime_task(
            runtime,
            "manual_analysis",
        )

        deleted = await asyncio.to_thread(
            setup_storage.delete_learning_setup,
            runtime.identity,
            id_value,
        )

        runtime.manual_analysis.reset()

        _invalidate_strategy_cache(runtime)

    response = snapshot(runtime)

    response["learning_action"] = "deleted"

    response["id"] = id_value

    response["learning_deleted"] = deleted

    response["learning_trades"] = await asyncio.to_thread(
        setup_storage.load_learning_setups,
        runtime.identity,
    )

    await websocket.send_text(
        _json_dumps(response)
    )

    return runtime


# ============================================================================
# LEARNING LOAD
# ============================================================================

async def handle_learning_load(
    websocket: Any,
    runtime: RuntimeContext,
) -> RuntimeContext:
    """Load saved Learning trades for the current TradingBot identity."""

    learning_trades = await asyncio.to_thread(
        setup_storage.load_learning_setups,
        runtime.identity,
    )

    await websocket.send_text(
        _json_dumps({
            "learning_action": "loaded",
            "success": True,
            "symbol": runtime.market,
            "learning_trades": learning_trades,
        })
    )

    return runtime
