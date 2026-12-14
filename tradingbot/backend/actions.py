# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import copy
from typing import Any, Dict, Optional

from fastapi import WebSocket

if __package__:
    from . import models as model_service
    from . import setups as setup_storage
    from . import strategy as strategy_engine
    from . import trading as trading_engine

    from .config import LOGGER
    from .exports import handle_model_export
    from .identity import (
        _cleanup_runtime_directory,
        _learning_archive_lock,
    )
    from .learning import manual_analysis_loop
    from .markets import (
        _handle_market_switch,
        _switch_runtime_timeframe,
        _update_market_data,
    )
    from .models import (
        approve_model_for_runtime,
        load_ai_runtime,
    )
    from .runtime import RuntimeContext
    from .snapshots import (
        _invalidate_strategy_cache,
        _json_dumps,
        broadcast_snapshot,
        send_snapshot,
        snapshot,
    )
    from .tasks import (
        _active_model_operation,
        _cancel_runtime_task,
        _send_operation_conflict,
        _start_runtime_task,
    )
    from .testing import (
        _resolve_testing_model_filename,
        historical_testing_loop,
        testing_loop,
    )
    from .training import (
        _prepare_ai_data_for_runtime,
        evaluation_loop,
        training_loop,
    )
    from .webmode import VerifiedTradingBotClaims

else:
    import models as model_service
    import setups as setup_storage
    import strategy as strategy_engine
    import trading as trading_engine

    from config import LOGGER
    from exports import handle_model_export
    from identity import (
        _cleanup_runtime_directory,
        _learning_archive_lock,
    )
    from learning import manual_analysis_loop
    from markets import (
        _handle_market_switch,
        _switch_runtime_timeframe,
        _update_market_data,
    )
    from models import (
        approve_model_for_runtime,
        load_ai_runtime,
    )
    from runtime import RuntimeContext
    from snapshots import (
        _invalidate_strategy_cache,
        _json_dumps,
        broadcast_snapshot,
        send_snapshot,
        snapshot,
    )
    from tasks import (
        _active_model_operation,
        _cancel_runtime_task,
        _send_operation_conflict,
        _start_runtime_task,
    )
    from testing import (
        _resolve_testing_model_filename,
        historical_testing_loop,
        testing_loop,
    )
    from training import (
        _prepare_ai_data_for_runtime,
        evaluation_loop,
        training_loop,
    )
    from webmode import VerifiedTradingBotClaims


# ============================================================================
# MARKET AND CHART ACTIONS
# ============================================================================

async def _handle_market_and_chart_actions(
    websocket: WebSocket,
    runtime: RuntimeContext,
    claims: Optional[VerifiedTradingBotClaims],
    message: Dict[str, Any],
    action: str,
) -> Optional[RuntimeContext]:
    """Handle market switching, timeframe switching and chart synchronization."""

    if action == "symbol":
        new_runtime = await _handle_market_switch(
            websocket,
            runtime,
            claims,
            message.get("symbol", ""),
        )

        await send_snapshot(
            websocket,
            new_runtime,
        )

        return new_runtime

    if action == "timeframe":
        timeframe = str(
            message.get("timeframe", "")
        ).strip().upper()

        await _switch_runtime_timeframe(
            runtime,
            timeframe,
        )

        await send_snapshot(
            websocket,
            runtime,
        )

        return runtime

    if action == "update_data":
        return await _update_market_data(
            websocket,
            runtime,
            message.get("request_id"),
        )

    return None


# ============================================================================
# TESTING MODEL ACTIONS
# ============================================================================

async def _handle_testing_model_actions(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
    action: str,
) -> bool:
    """Handle available testing models and model selection."""

    if action in {
        "testing_models",
        "list_testing_models",
        "load_testing_models",
    }:
        response = snapshot(runtime)

        response["testing_models"] = (
            model_service._load_testing_models(runtime)
        )

        response["available_models"] = response["testing_models"]

        await websocket.send_text(
            _json_dumps(response)
        )

        return True

    if action in {
        "select_testing_model",
        "testing_select_model",
        "select_model",
    }:
        requested_filename = message.get(
            "model_filename",
            message.get("filename"),
        )

        selected_filename = _resolve_testing_model_filename(
            runtime,
            requested_filename,
        )

        testing_task = runtime.get_task("testing")

        task_is_running = (
            testing_task is not None
            and not testing_task.done()
        )

        if (
            task_is_running
            or runtime.testing_analysis.analysis_status == "running"
        ):
            response = snapshot(runtime)

            response["success"] = False
            response["error"] = (
                "Stop the current AI TESTING run before selecting another model."
            )

            await websocket.send_text(
                _json_dumps(response)
            )

            return True

        previous_filename = (
            runtime.testing_analysis.selected_model_filename
        )

        if previous_filename != selected_filename:
            runtime.reset_testing_analysis(
                preserve_results=False,
                preserve_selection=False,
            )

        runtime.select_testing_model(
            selected_filename
        )

        _invalidate_strategy_cache(runtime)

        response = snapshot(runtime)

        response["success"] = True
        response["selected_model_filename"] = selected_filename

        await websocket.send_text(
            _json_dumps(response)
        )

        return True

    return False


# ============================================================================
# TRADING DISPLAY AND SETUP ACTIONS
# ============================================================================

async def _handle_trading_setup_actions(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
    action: str,
) -> bool:
    """Handle trade display source and pending setup actions."""

    if action in {
        "trade_display_source",
        "set_trade_display_source",
        "trade_source",
    }:
        selected_source = runtime.set_trade_display_source(
            str(
                message.get(
                    "source",
                    message.get("value", ""),
                )
            ).strip().lower().replace(" ", "_")
        )

        response = snapshot(runtime)

        response["success"] = True
        response["trade_display_source"] = selected_source

        await websocket.send_text(
            _json_dumps(response)
        )

        return True

    if action in {
        "set_setup",
        "setup_candidate",
        "candidate_setup",
        "predict_setup",
    }:
        setup = message.get(
            "setup",
            message.get("candidate_setup"),
        )

        if not isinstance(setup, dict):
            raise ValueError(
                "A setup candidate mapping is required."
            )

        candidate = copy.deepcopy(setup)

        candidate.setdefault(
            "market",
            runtime.market,
        )
        candidate.setdefault(
            "user_id",
            runtime.user_id,
        )
        candidate.setdefault(
            "strategy_id",
            runtime.strategy_id,
        )
        candidate.setdefault(
            "tradingbot_id",
            runtime.tradingbot_id,
        )

        candidate_timeframe = str(
            candidate.get("entry_timeframe")
            or candidate.get("timeframe")
            or runtime.active_timeframe
        ).strip().upper()

        candidate["entry_timeframe"] = candidate_timeframe

        candidate.setdefault(
            "setup_timeframe",
            candidate_timeframe,
        )

        runtime.set_pending_setup(
            candidate,
            timeframe=candidate_timeframe,
        )

        _invalidate_strategy_cache(runtime)

        await send_snapshot(
            websocket,
            runtime,
        )

        return True

    if action in {
        "clear_setup",
        "clear_candidate",
        "clear_pending_setup",
    }:
        timeframe = message.get("timeframe")

        runtime.clear_pending_setup(
            timeframe=timeframe,
        )

        _invalidate_strategy_cache(runtime)

        await send_snapshot(
            websocket,
            runtime,
        )

        return True

    return False


# ============================================================================
# MANUAL ANALYSIS ACTIONS
# ============================================================================

async def _handle_manual_analysis_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
) -> None:
    """Start manual analysis without creating duplicate runtime tasks."""
    manual = runtime.manual_analysis

    existing = runtime.get_task("manual_analysis")

    if existing is not None and not existing.done():
        await send_snapshot(
            websocket,
            runtime,
        )
        return

    manual.reset()

    manual.results_source = "manual"
    manual.analysis_status = "manual_analysis"
    manual.analysis_phase = "manual_analysis"
    manual.analysis_started = True

    manual.startup_stage = "Manual analysis"
    manual.startup_progress = 70
    manual.startup_message = (
        f"Starting MANUAL ANALYSIS for {runtime.market}..."
    )

    runtime.results_source = "manual"

    _start_runtime_task(
        runtime,
        "manual_analysis",
        manual_analysis_loop(runtime),
    )

    await send_snapshot(
        websocket,
        runtime,
    )


# ============================================================================
# AI DATA PREPARATION ACTION
# ============================================================================

async def _handle_prepare_ai_data_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
) -> None:
    """Prepare and validate the market dataset for AI training."""

    active_operation = _active_model_operation(runtime)

    if active_operation is not None:
        await _send_operation_conflict(
            websocket,
            runtime,
            "prepare_ai_data",
        )
        return

    result = await asyncio.to_thread(
        _prepare_ai_data_for_runtime,
        runtime,
    )

    response = snapshot(runtime)

    response["ai_data_preparation"] = result

    await websocket.send_text(
        _json_dumps(response)
    )


# ============================================================================
# TRAINING ACTION
# ============================================================================

async def _handle_training_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
) -> None:
    """Start model training while protecting the Learning archive."""

    async with _learning_archive_lock(runtime):
        existing = runtime.get_task("training")

        if existing is not None and not existing.done():
            await send_snapshot(
                websocket,
                runtime,
            )
            return

        active_operation = _active_model_operation(runtime)

        if active_operation is not None:
            await _send_operation_conflict(
                websocket,
                runtime,
                "training",
            )
            return

        await _cancel_runtime_task(
            runtime,
            "testing",
        )

        await _cancel_runtime_task(
            runtime,
            "manual_analysis",
        )

        _start_runtime_task(
            runtime,
            "training",
            training_loop(runtime),
        )

    await send_snapshot(
        websocket,
        runtime,
    )


# ============================================================================
# EVALUATION ACTION
# ============================================================================

async def _handle_evaluation_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> None:
    """Start held-out evaluation for one selected model version."""

    existing = runtime.get_task("evaluation")

    if existing is not None and not existing.done():
        await send_snapshot(
            websocket,
            runtime,
        )
        return

    active_operation = _active_model_operation(runtime)

    if active_operation is not None:
        await _send_operation_conflict(
            websocket,
            runtime,
            "evaluation",
        )
        return

    await _cancel_runtime_task(
        runtime,
        "testing",
    )

    version_id = message.get("model_version_id")

    _start_runtime_task(
        runtime,
        "evaluation",
        evaluation_loop(
            runtime,
            version_id,
        ),
    )

    await send_snapshot(
        websocket,
        runtime,
    )


# ============================================================================
# AUTONOMOUS TESTING ACTION
# ============================================================================

async def _handle_testing_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> None:
    """Start autonomous candle-by-candle testing with one selected model."""

    existing = runtime.get_task("testing")

    if existing is not None and not existing.done():
        await send_snapshot(
            websocket,
            runtime,
        )
        return

    active_operation = _active_model_operation(runtime)

    if active_operation is not None:
        await _send_operation_conflict(
            websocket,
            runtime,
            "testing",
        )
        return

    selected_filename = _resolve_testing_model_filename(
        runtime,
        message.get(
            "model_filename",
            message.get("filename"),
        ),
    )

    runtime.select_testing_model(
        selected_filename
    )

    _start_runtime_task(
        runtime,
        "testing",
        testing_loop(
            runtime,
            selected_filename,
        ),
    )

    await send_snapshot(
        websocket,
        runtime,
    )


# ============================================================================
# TESTING CANCELLATION ACTION
# ============================================================================

async def _handle_stop_testing_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
) -> None:
    """Cancel the active autonomous testing task."""

    await _cancel_runtime_task(
        runtime,
        "testing",
    )

    if runtime.testing_analysis.analysis_status == "running":
        runtime.pause_testing_analysis(
            "AI backtest was cancelled by the user."
        )

    await send_snapshot(
        websocket,
        runtime,
    )


# ============================================================================
# HISTORICAL TESTING ACTION
# ============================================================================

async def _handle_historical_testing_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> None:
    """Start the independent chronological test for one model version."""

    existing = runtime.get_task("historical_test")

    if existing is not None and not existing.done():
        await send_snapshot(
            websocket,
            runtime,
        )
        return

    active_operation = _active_model_operation(runtime)

    if active_operation is not None:
        await _send_operation_conflict(
            websocket,
            runtime,
            "historical_test",
        )
        return

    await _cancel_runtime_task(
        runtime,
        "testing",
    )

    version_id = message.get("model_version_id")

    _start_runtime_task(
        runtime,
        "historical_test",
        historical_testing_loop(
            runtime,
            version_id,
        ),
    )

    await send_snapshot(
        websocket,
        runtime,
    )


# ============================================================================
# MODEL APPROVAL ACTION
# ============================================================================

async def _handle_model_approval_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> None:
    """Approve a tested model and activate the exact approved version."""

    active_operation = _active_model_operation(runtime)

    if active_operation is not None:
        await _send_operation_conflict(
            websocket,
            runtime,
            "approve_model",
        )
        return

    result = await asyncio.to_thread(
        approve_model_for_runtime,
        runtime,
        message.get("model_version_id"),
    )

    if (
        isinstance(result, dict)
        and str(
            result.get("model_status", "")
        ).upper() == "APPROVED"
    ):
        cleanup_result = await asyncio.to_thread(
            _cleanup_runtime_directory,
            runtime,
            expected_model_version_id=str(
                result.get("model_version_id", "")
            ),
        )

        result["runtime_cleanup"] = cleanup_result

    response = snapshot(runtime)

    response["model_approval"] = result

    await websocket.send_text(
        _json_dumps(response)
    )


# ============================================================================
# MODEL RELOAD ACTION
# ============================================================================

async def _handle_model_reload_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
) -> None:
    """Reload the currently approved model into the runtime."""

    loaded = await asyncio.to_thread(
        load_ai_runtime,
        runtime,
    )

    _invalidate_strategy_cache(runtime)

    response = snapshot(runtime)

    response["model_reload"] = {
        "success": loaded,
        "error": runtime.ai_error,
        "model_version_id": runtime.ai_model_version,
    }

    await websocket.send_text(
        _json_dumps(response)
    )


# ============================================================================
# AI TIMELINE ACTION
# ============================================================================

async def _handle_timeline_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> None:
    """Build a market timeline from persisted AI data."""

    ai_api = model_service.ai

    if (
        ai_api is None
        or not callable(
            getattr(ai_api, "build_timeline_from_storage", None)
        )
    ):
        raise model_service.AIIntegrationPending(
            "ai.py does not expose build_timeline_from_storage()."
        )

    timeline = await asyncio.to_thread(
        ai_api.build_timeline_from_storage,
        runtime.market,
        identity=runtime.identity,
        timeframe=message.get("timeframe"),
        start_time=message.get("start_time"),
        end_time_exclusive=message.get("end_time_exclusive"),
        as_of_time=message.get("as_of_time"),
    )

    await websocket.send_text(
        _json_dumps({
            "type": "timeline",
            "success": True,
            "symbol": runtime.market,
            "identity": runtime.identity.as_dict(),
            "timeline": timeline,
        })
    )


# ============================================================================
# ENGINE CAPABILITIES ACTION
# ============================================================================

async def _handle_engine_capabilities_action(
    websocket: WebSocket,
) -> None:
    """Return the available AI engine capabilities."""

    ai_api = model_service.ai

    if (
        ai_api is None
        or not callable(
            getattr(ai_api, "get_engine_capabilities", None)
        )
    ):
        raise model_service.AIIntegrationPending(
            "ai.py does not expose get_engine_capabilities()."
        )

    capabilities = ai_api.get_engine_capabilities(
        import_modules=False,
    )

    await websocket.send_text(
        _json_dumps({
            "type": "engine_capabilities",
            "success": True,
            "capabilities": capabilities,
        })
    )


# ============================================================================
# STOP ACTION
# ============================================================================

async def _handle_stop_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
) -> None:
    """Stop interruptible runtime tasks and disable trading."""

    for task_name in (
        "testing",
        "manual_analysis",
    ):
        await _cancel_runtime_task(
            runtime,
            task_name,
        )

    active_operation = _active_model_operation(runtime)

    runtime.current_session.trading_enabled = False

    if active_operation is None:
        runtime.current_session.running = False

        runtime.set_startup_progress(
            "Stopped",
            100,
            "TradingBot stopped.",
        )

    else:
        runtime.set_startup_progress(
            "Trading stopped",
            100,
            f"Trading is disabled. The active {active_operation} "
            "operation will finish safely.",
        )

    await send_snapshot(
        websocket,
        runtime,
    )


# ============================================================================
# LEARNING SAVE ACTION
# ============================================================================

async def _handle_learning_save_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> None:
    """Save one manual Learning setup."""

    setup = message.get("setup")

    if not isinstance(setup, dict):
        raise ValueError(
            "Invalid learning setup data."
        )

    async with _learning_archive_lock(runtime):
        if _active_model_operation(runtime) == "training":
            await _send_operation_conflict(
                websocket,
                runtime,
                "learning_save",
            )
            return

        await _cancel_runtime_task(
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


# ============================================================================
# LEARNING DELETE ACTION
# ============================================================================

async def _handle_learning_delete_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> None:
    """Delete one manual Learning setup."""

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
        if _active_model_operation(runtime) == "training":
            await _send_operation_conflict(
                websocket,
                runtime,
                "learning_delete",
            )
            return

        await _cancel_runtime_task(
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


# ============================================================================
# LEARNING LOAD ACTION
# ============================================================================

async def _handle_learning_load_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
) -> None:
    """Load saved manual Learning setups."""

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


# ============================================================================
# TRADE DETAIL ACTION
# ============================================================================

async def _handle_trade_detail_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> None:
    """Return detailed information for one stored trade."""

    raw_id = message.get("id")

    try:
        if isinstance(raw_id, bool):
            raise ValueError

        id_value = int(raw_id)

        if id_value <= 0:
            raise ValueError

    except (TypeError, ValueError, OverflowError):
        await websocket.send_text(
            _json_dumps({
                "type": "trade_detail",
                "success": False,
                "error": "Invalid id.",
            })
        )
        return

    detail = trading_engine.get_trade_detail(
        runtime,
        id_value,
    )

    await websocket.send_text(
        _json_dumps({
            "type": "trade_detail",
            "success": detail is not None,
            "id": id_value,
            "symbol": runtime.market,
            "timeframe": runtime.active_timeframe,
            "trade": detail,
            "error": (
                None
                if detail is not None
                else f"Trade #{id_value} was not found."
            ),
        })
    )


# ============================================================================
# CHART VIEWPORT ACTION
# ============================================================================

async def _handle_viewport_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> None:
    """Calculate strategy levels for the requested chart viewport."""

    try:
        from_time = int(
            message.get("from", 0)
        )

        to_time = int(
            message.get("to", 0)
        )

    except (TypeError, ValueError):
        raise ValueError(
            "Invalid viewport range."
        )

    view_levels = strategy_engine.find_levels_for_view(
        runtime.get_chart_data(),
        from_time,
        to_time,
    )

    response = snapshot(runtime)

    response["levels"] = view_levels

    await websocket.send_text(
        _json_dumps(response)
    )


# ============================================================================
# TRADING CONTROL ACTIONS
# ============================================================================

async def _handle_trading_control_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    action: str,
) -> bool:
    """Enable or disable trading through the trading engine."""

    if action == "stop_trading":
        trading_engine.stop_trading(runtime)

        await send_snapshot(
            websocket,
            runtime,
        )

        return True

    if action == "enable_trading":
        trading_engine.enable_trading(runtime)

        await send_snapshot(
            websocket,
            runtime,
        )

        return True

    return False


# ============================================================================
# MAIN WEBSOCKET ACTION ROUTER
# ============================================================================

async def _handle_action(
    websocket: WebSocket,
    runtime: RuntimeContext,
    claims: Optional[VerifiedTradingBotClaims],
    message: Dict[str, Any],
) -> RuntimeContext:
    """Route one frontend WebSocket action to its responsible module."""

    action = str(
        message.get("action", "")
    ).strip().lower()

    # ------------------------------------------------------------------------
    # Market and chart actions
    # ------------------------------------------------------------------------

    market_result = await _handle_market_and_chart_actions(
        websocket,
        runtime,
        claims,
        message,
        action,
    )

    if market_result is not None:
        return market_result

    # ------------------------------------------------------------------------
    # Testing model selection
    # ------------------------------------------------------------------------

    handled = await _handle_testing_model_actions(
        websocket,
        runtime,
        message,
        action,
    )

    if handled:
        return runtime

    # ------------------------------------------------------------------------
    # Model export
    # ------------------------------------------------------------------------

    if action in {
        "export_model",
        "export",
    }:
        return await handle_model_export(
            websocket,
            runtime,
            message,
        )

    # ------------------------------------------------------------------------
    # Trading display and setup actions
    # ------------------------------------------------------------------------

    handled = await _handle_trading_setup_actions(
        websocket,
        runtime,
        message,
        action,
    )

    if handled:
        return runtime

    # ------------------------------------------------------------------------
    # Manual analysis
    # ------------------------------------------------------------------------

    if action == "manual_analysis":
        await _handle_manual_analysis_action(
            websocket,
            runtime,
        )
        return runtime

    # ------------------------------------------------------------------------
    # AI data preparation
    # ------------------------------------------------------------------------

    if action == "prepare_ai_data":
        await _handle_prepare_ai_data_action(
            websocket,
            runtime,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------------

    if action in {
        "training",
        "play",
    }:
        await _handle_training_action(
            websocket,
            runtime,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------------

    if action in {
        "evaluation",
        "evaluate_model",
        "evaluate",
    }:
        await _handle_evaluation_action(
            websocket,
            runtime,
            message,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Autonomous testing
    # ------------------------------------------------------------------------

    if action in {
        "testing",
        "testing_analysis",
        "ai_testing",
        "start_testing",
    }:
        await _handle_testing_action(
            websocket,
            runtime,
            message,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Stop autonomous testing
    # ------------------------------------------------------------------------

    if action in {
        "stop_testing",
        "cancel_testing",
    }:
        await _handle_stop_testing_action(
            websocket,
            runtime,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Historical model testing
    # ------------------------------------------------------------------------

    if action in {
        "historical_test",
        "model_test",
    }:
        await _handle_historical_testing_action(
            websocket,
            runtime,
            message,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Model approval
    # ------------------------------------------------------------------------

    if action in {
        "approve_model",
        "approve_model_version",
    }:
        await _handle_model_approval_action(
            websocket,
            runtime,
            message,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Model reload
    # ------------------------------------------------------------------------

    if action in {
        "reload_model",
        "load_model",
    }:
        await _handle_model_reload_action(
            websocket,
            runtime,
        )
        return runtime

    # ------------------------------------------------------------------------
    # AI timeline
    # ------------------------------------------------------------------------

    if action == "timeline":
        await _handle_timeline_action(
            websocket,
            runtime,
            message,
        )
        return runtime

    # ------------------------------------------------------------------------
    # AI engine capabilities
    # ------------------------------------------------------------------------

    if action == "engine_capabilities":
        await _handle_engine_capabilities_action(
            websocket,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Stop TradingBot
    # ------------------------------------------------------------------------

    if action == "stop":
        await _handle_stop_action(
            websocket,
            runtime,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Learning actions
    # ------------------------------------------------------------------------

    if action == "learning_save":
        await _handle_learning_save_action(
            websocket,
            runtime,
            message,
        )
        return runtime

    if action == "learning_delete":
        await _handle_learning_delete_action(
            websocket,
            runtime,
            message,
        )
        return runtime

    if action == "learning_load":
        await _handle_learning_load_action(
            websocket,
            runtime,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Trade detail
    # ------------------------------------------------------------------------

    if action == "trade_detail":
        await _handle_trade_detail_action(
            websocket,
            runtime,
            message,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Chart viewport
    # ------------------------------------------------------------------------

    if action == "viewport":
        await _handle_viewport_action(
            websocket,
            runtime,
            message,
        )
        return runtime

    # ------------------------------------------------------------------------
    # Trading controls
    # ------------------------------------------------------------------------

    handled = await _handle_trading_control_action(
        websocket,
        runtime,
        action,
    )

    if handled:
        return runtime

    # ------------------------------------------------------------------------
    # Unknown action
    # ------------------------------------------------------------------------

    await websocket.send_text(
        _json_dumps({
            "success": False,
            "error": f"Unknown action: {action}",
        })
    )

    return runtime