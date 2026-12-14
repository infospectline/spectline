# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Dict, Optional

from fastapi import WebSocket, WebSocketDisconnect

if __package__:
    from .config import CHART_IO_LOCK, CHART_SERVICE, LOGGER
    from .identity import (
        _get_or_create_runtime,
        _identity_for_market,
    )
    from .models import load_ai_runtime
    from .runtime import RuntimeContext
    from .snapshots import (
        _invalidate_strategy_cache,
        _json_dumps,
        broadcast_snapshot,
        send_snapshot,
        snapshot,
    )
    from .tasks import _cancel_runtime_task
    from .webmode import (
        VerifiedTradingBotClaims,
        disconnect_customer_connection,
    )
else:
    from config import CHART_IO_LOCK, CHART_SERVICE, LOGGER
    from identity import (
        _get_or_create_runtime,
        _identity_for_market,
    )
    from models import load_ai_runtime
    from runtime import RuntimeContext
    from snapshots import (
        _invalidate_strategy_cache,
        _json_dumps,
        broadcast_snapshot,
        send_snapshot,
        snapshot,
    )
    from tasks import _cancel_runtime_task
    from webmode import (
        VerifiedTradingBotClaims,
        disconnect_customer_connection,
    )


# ============================================================================
# RUNTIME CHART LOADING
# ============================================================================

async def _load_runtime_chart(runtime: RuntimeContext) -> None:
    """Load historical chart data for one runtime."""
    async with CHART_IO_LOCK:
        candles = await asyncio.to_thread(
            CHART_SERVICE.load_runtime_history,
            runtime,
        )

    _invalidate_strategy_cache(runtime)

    runtime.startup_stage = "Chart ready"
    runtime.startup_progress = 100
    runtime.startup_message = (
        f"{runtime.market} {runtime.active_timeframe} ready. "
        f"{len(candles):,} candles loaded."
    )


# ============================================================================
# MARKET SYMBOL SWITCHING
# ============================================================================

async def _handle_market_switch(
    websocket: WebSocket,
    current_runtime: RuntimeContext,
    claims: Optional[VerifiedTradingBotClaims],
    new_market: str,
) -> RuntimeContext:
    """Switch the active runtime to another market."""
    market = str(new_market).strip().upper()

    if not market:
        raise ValueError("Market symbol must not be empty.")

    identity = _identity_for_market(
        market,
        claims,
        current_identity=current_runtime.identity,
    )

    new_runtime = _get_or_create_runtime(
        identity,
        current_runtime.active_timeframe,
    )

    if new_runtime is current_runtime:
        return current_runtime

    await _cancel_runtime_task(
        current_runtime,
        "testing",
    )

    disconnect_customer_connection(
        websocket,
        current_runtime,
    )

    new_runtime.add_websocket_client(websocket)

    if not new_runtime.get_chart_data():
        try:
            await _load_runtime_chart(new_runtime)

        except Exception as error:
            new_runtime.startup_stage = "Chart error"
            new_runtime.startup_progress = 100
            new_runtime.startup_message = str(error)

    load_ai_runtime(new_runtime)

    _invalidate_strategy_cache(new_runtime)

    return new_runtime


# ============================================================================
# TIMEFRAME SWITCHING
# ============================================================================

async def _switch_runtime_timeframe(
    runtime: RuntimeContext,
    timeframe: str,
) -> None:
    """Switch the active chart timeframe and refresh its runtime data."""
    selected_timeframe = str(timeframe).strip().upper()

    await _cancel_runtime_task(
        runtime,
        "testing",
    )

    async with CHART_IO_LOCK:
        await asyncio.to_thread(
            CHART_SERVICE.switch_timeframe,
            runtime,
            selected_timeframe,
        )

    _invalidate_strategy_cache(runtime)


# ============================================================================
# MARKET DATA SYNCHRONIZATION
# ============================================================================

async def _update_market_data(
    websocket: WebSocket,
    runtime: RuntimeContext,
    request_id: Optional[str] = None,
) -> RuntimeContext:
    """Synchronize local chart archives with MT5 and refresh the active runtime."""
    if runtime.update_data_status == "running":
        response = snapshot(runtime)

        response["success"] = False
        response["error"] = "Chart data update is already running."

        try:
            await websocket.send_text(
                _json_dumps(response)
            )

        except WebSocketDisconnect:
            LOGGER.info(
                "WebSocket disconnected while reporting active update."
            )

        return runtime

    request_id = str(
        request_id or uuid.uuid4().hex
    )

    runtime.set_update_data_state(
        "running",
        request_id=request_id,
    )

    runtime.set_startup_progress(
        "Updating chart data",
        0,
        "Synchronizing local chart archives with MT5...",
    )

    try:
        await send_snapshot(
            websocket,
            runtime,
        )

    except WebSocketDisconnect:
        LOGGER.info(
            "WebSocket disconnected during chart update startup."
        )

    progress_loop = asyncio.get_running_loop()

    def on_chart_update_progress(
        progress_data: Dict[str, Any],
    ) -> None:
        """Forward chart synchronization progress to connected clients."""
        if not isinstance(progress_data, dict):
            return

        runtime.set_startup_progress(
            str(
                progress_data.get(
                    "startup_stage",
                    "Updating chart data",
                )
            ),
            int(
                progress_data.get(
                    "startup_progress",
                    0,
                )
            ),
            str(
                progress_data.get(
                    "startup_message",
                    "",
                )
            ),
        )

        asyncio.run_coroutine_threadsafe(
            broadcast_snapshot(runtime),
            progress_loop,
        )

    try:
        await _cancel_runtime_task(
            runtime,
            "testing",
        )

        async with CHART_IO_LOCK:
            result = await asyncio.to_thread(
                CHART_SERVICE.update_all_chart_data,
                progress_callback=on_chart_update_progress,
            )

            if not isinstance(result, dict):
                raise TypeError(
                    "Chart update returned an invalid result."
                )

            if result.get("success"):
                await asyncio.to_thread(
                    CHART_SERVICE.load_runtime_history,
                    runtime,
                    runtime.active_timeframe,
                )

        if result.get("success"):
            load_ai_runtime(runtime)

        _invalidate_strategy_cache(runtime)

        update_success = bool(result.get("success"))

        runtime.set_startup_progress(
            "Chart ready" if update_success else "Update unavailable",
            100,
            result.get(
                "message",
                "Chart update finished.",
            ),
        )

        runtime.set_update_data_state(
            "completed" if update_success else "failed",
            request_id=request_id,
            result=result,
        )

    except Exception as error:
        LOGGER.exception(
            "Chart data update failed for %s",
            runtime.key,
        )

        result = {
            "success": False,
            "message": f"Chart update failed: {error}",
            "errors": [str(error)],
        }

        _invalidate_strategy_cache(runtime)

        runtime.set_startup_progress(
            "Update unavailable",
            100,
            result["message"],
        )

        runtime.set_update_data_state(
            "failed",
            request_id=request_id,
            result=result,
        )

    await broadcast_snapshot(runtime)

    return runtime