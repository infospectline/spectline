# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

if __package__:
    from .actions import _handle_action
    from .config import DEFAULT_MARKET, DEFAULT_TIMEFRAME, LOGGER
    from .identity import (
        _get_or_create_runtime,
        _identity_for_market,
    )
    from .markets import _load_runtime_chart
    from .models import load_ai_runtime
    from .runtime import RuntimeContext
    from .snapshots import (
        _json_dumps,
        send_snapshot,
        startup_snapshot,
    )
    from .webmode import (
        AuthenticationError,
        VerifiedTradingBotClaims,
        accept_customer_connection,
        authenticate_websocket,
        disconnect_customer_connection,
        reject_websocket,
    )
else:
    from actions import _handle_action
    from config import DEFAULT_MARKET, DEFAULT_TIMEFRAME, LOGGER
    from identity import (
        _get_or_create_runtime,
        _identity_for_market,
    )
    from markets import _load_runtime_chart
    from models import load_ai_runtime
    from runtime import RuntimeContext
    from snapshots import (
        _json_dumps,
        send_snapshot,
        startup_snapshot,
    )
    from webmode import (
        AuthenticationError,
        VerifiedTradingBotClaims,
        accept_customer_connection,
        authenticate_websocket,
        disconnect_customer_connection,
        reject_websocket,
    )


# ============================================================================
# WEBSOCKET ROUTER
# ============================================================================

router = APIRouter()


# ============================================================================
# WEBSOCKET MESSAGE RECEIVING
# ============================================================================

async def _receive_websocket_message(
    websocket: WebSocket,
) -> Optional[str]:
    """Receive one WebSocket message and handle connection closure."""
    try:
        return await websocket.receive_text()

    except WebSocketDisconnect:
        LOGGER.info(
            "WebSocket disconnected while waiting for a message."
        )
        return None

    except RuntimeError as error:
        if "WebSocket is not connected" in str(error):
            LOGGER.info(
                "WebSocket already closed. Stopping receive loop."
            )
            return None

        raise


# ============================================================================
# WEBSOCKET JSON VALIDATION
# ============================================================================

async def _parse_websocket_message(
    websocket: WebSocket,
    raw_message: str,
) -> Optional[dict]:
    """Parse and validate one incoming JSON WebSocket message."""
    try:
        message = json.loads(raw_message)

    except json.JSONDecodeError:
        await websocket.send_text(
            _json_dumps({
                "success": False,
                "error": "Invalid JSON message.",
            })
        )
        return None

    if not isinstance(message, dict):
        await websocket.send_text(
            _json_dumps({
                "success": False,
                "error": "WebSocket message must be a JSON object.",
            })
        )
        return None

    return message


# ============================================================================
# WEBSOCKET ERROR COMMUNICATION
# ============================================================================

async def _send_websocket_action_error(
    websocket: WebSocket,
    runtime: RuntimeContext,
    error: Exception,
) -> bool:
    """Send an action error response without assuming the connection is open."""
    response = {
        "ready": False,
        "loading": False,
        "success": False,
        "symbol": runtime.market,
        "timeframe": runtime.active_timeframe,
        "session_id": runtime.session_id,
        "startup_stage": "Error",
        "startup_progress": 100,
        "startup_message": str(error),
        "analysis_status": "error",
    }

    try:
        await websocket.send_text(
            _json_dumps(response)
        )
        return True

    except (WebSocketDisconnect, RuntimeError):
        LOGGER.info(
            "WebSocket disconnected while sending error response."
        )
        return False


# ============================================================================
# WEBSOCKET CONNECTION INITIALIZATION
# ============================================================================

async def _initialize_websocket_runtime(
    websocket: WebSocket,
    claims: VerifiedTradingBotClaims,
) -> RuntimeContext:
    """Authenticate the client runtime context and initialize its market data."""
    identity = _identity_for_market(
        DEFAULT_MARKET,
        claims,
    )

    runtime = _get_or_create_runtime(
        identity,
        DEFAULT_TIMEFRAME,
    )

    await accept_customer_connection(
        websocket,
        runtime,
    )

    if not runtime.get_chart_data():
        try:
            await _load_runtime_chart(runtime)

        except Exception as error:
            runtime.startup_stage = "Chart unavailable"
            runtime.startup_progress = 100
            runtime.startup_message = str(error)

            LOGGER.warning(
                "Initial chart load failed for %s: %s",
                runtime.key,
                error,
            )

    load_ai_runtime(runtime)

    return runtime


# ============================================================================
# WEBSOCKET STARTUP COMMUNICATION
# ============================================================================

async def _send_websocket_startup(
    websocket: WebSocket,
    runtime: RuntimeContext,
) -> None:
    """Send the initial startup state and the current chart snapshot."""
    await websocket.send_text(
        _json_dumps(
            startup_snapshot(runtime)
        )
    )

    if runtime.get_chart_data():
        await send_snapshot(
            websocket,
            runtime,
        )


# ============================================================================
# WEBSOCKET MESSAGE LOOP
# ============================================================================

async def _websocket_message_loop(
    websocket: WebSocket,
    runtime: RuntimeContext,
    claims: VerifiedTradingBotClaims,
) -> RuntimeContext:
    """Receive frontend messages and dispatch them to the action router."""
    while True:
        raw_message = await _receive_websocket_message(
            websocket
        )

        if raw_message is None:
            break

        message = await _parse_websocket_message(
            websocket,
            raw_message,
        )

        if message is None:
            continue

        try:
            runtime = await _handle_action(
                websocket,
                runtime,
                claims,
                message,
            )

        except WebSocketDisconnect:
            LOGGER.info(
                "WebSocket disconnected while processing action: %s",
                message.get("action"),
            )
            break

        except Exception as error:
            LOGGER.exception(
                "WebSocket action failed: %s",
                message.get("action"),
            )

            response_sent = await _send_websocket_action_error(
                websocket,
                runtime,
                error,
            )

            if not response_sent:
                break

    return runtime


# ============================================================================
# WEBSOCKET ENTRY POINT
# ============================================================================

@router.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
) -> None:
    """Authenticate a frontend connection and manage its complete lifecycle."""
    claims: Optional[VerifiedTradingBotClaims] = None
    runtime: Optional[RuntimeContext] = None

    try:
        claims = await authenticate_websocket(
            websocket
        )

        runtime = await _initialize_websocket_runtime(
            websocket,
            claims,
        )

        await _send_websocket_startup(
            websocket,
            runtime,
        )

        runtime = await _websocket_message_loop(
            websocket,
            runtime,
            claims,
        )

    except AuthenticationError as error:
        LOGGER.warning(
            "WebSocket authentication rejected: %s",
            str(error),
        )

        await reject_websocket(
            websocket,
            code=1008,
            reason=str(error),
        )

    except WebSocketDisconnect:
        LOGGER.info(
            "WebSocket disconnected."
        )

    except Exception as error:
        LOGGER.exception(
            "WebSocket connection failed: %s",
            error,
        )

        try:
            await reject_websocket(
                websocket,
                code=1011,
                reason="Backend connection failed.",
            )

        except Exception:
            pass

    finally:
        if runtime is not None:
            disconnect_customer_connection(
                websocket,
                runtime,
            )