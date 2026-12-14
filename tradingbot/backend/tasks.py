# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
from typing import Any, Optional, Tuple

from fastapi import WebSocket

if __package__:
    from .config import LOGGER, MODEL_OPERATION_TASKS
    from .runtime import RuntimeContext
    from .snapshots import _json_dumps, snapshot
else:
    from config import LOGGER, MODEL_OPERATION_TASKS
    from runtime import RuntimeContext
    from snapshots import _json_dumps, snapshot


# ============================================================================
# RUNTIME TASK MANAGEMENT
# ============================================================================

def _start_runtime_task(
    runtime: RuntimeContext,
    task_name: str,
    coroutine: Any,
) -> Tuple[asyncio.Task, bool]:
    """Start one runtime task and avoid leaking an unawaited coroutine."""
    existing = runtime.get_task(task_name)

    if existing is not None and not existing.done():
        close_method = getattr(coroutine, "close", None)

        if callable(close_method):
            close_method()

        return existing, False

    task = asyncio.create_task(coroutine)

    if hasattr(runtime, "register_task"):
        if not runtime.register_task(task_name, task):
            task.cancel()
            return runtime.get_task(task_name), False

    else:
        runtime.set_task(task_name, task)

    task.add_done_callback(
        lambda completed: runtime.clear_task(
            task_name,
            completed,
        )
    )

    return task, True


# ============================================================================
# ACTIVE MODEL OPERATION MANAGEMENT
# ============================================================================

def _active_model_operation(
    runtime: RuntimeContext,
) -> Optional[str]:
    """Return the active non-interruptible model operation, if any."""
    for task_name in MODEL_OPERATION_TASKS:
        task = runtime.get_task(task_name)

        if task is not None and not task.done():
            return task_name

    return None


# ============================================================================
# OPERATION CONFLICT COMMUNICATION
# ============================================================================

async def _send_operation_conflict(
    websocket: WebSocket,
    runtime: RuntimeContext,
    requested_operation: str,
) -> None:
    """Notify the frontend when another model operation is already running."""
    active_operation = _active_model_operation(runtime)

    response = snapshot(runtime)

    response["success"] = False
    response["operation_conflict"] = {
        "requested": requested_operation,
        "active": active_operation,
        "message": (
            f"Cannot start {requested_operation} while "
            f"{active_operation} is running. "
            "The active model operation is not interrupted because "
            "its worker thread cannot be safely cancelled."
        ),
    }

    await websocket.send_text(
        _json_dumps(response)
    )


# ============================================================================
# RUNTIME TASK CANCELLATION
# ============================================================================

async def _cancel_runtime_task(
    runtime: RuntimeContext,
    task_name: str,
) -> None:
    """Cancel an interruptible runtime task and wait for its completion."""
    task = runtime.get_task(task_name)

    if task is None or task.done():
        runtime.clear_task(task_name)
        return

    if task_name in MODEL_OPERATION_TASKS:
        LOGGER.warning(
            "Leaving non-interruptible model operation %s running for %s",
            task_name,
            runtime.key,
        )
        return

    task.cancel()

    await asyncio.gather(
        task,
        return_exceptions=True,
    )

    runtime.clear_task(
        task_name,
        task,
    )