# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import secrets
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import WebSocket
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask

if __package__:
    from .client import ensure_client_directories
    from .config import (
        EXPORT_DOWNLOAD_TOKENS,
        EXPORT_DOWNLOAD_TTL_SECONDS,
        EXPORT_LOCKS,
        LOGGER,
        WEB_MODE,
    )
    from . import models as model_service
    from .runtime import RuntimeContext
    from .snapshots import _json_dumps, snapshot
    from .testing import _resolve_testing_model_filename
else:
    from client import ensure_client_directories
    from config import (
        EXPORT_DOWNLOAD_TOKENS,
        EXPORT_DOWNLOAD_TTL_SECONDS,
        EXPORT_LOCKS,
        LOGGER,
        WEB_MODE,
    )
    import models as model_service
    from runtime import RuntimeContext
    from snapshots import _json_dumps, snapshot
    from testing import _resolve_testing_model_filename


# ============================================================================
# EXPORT LOCKS
# ============================================================================

def _get_export_lock(
    runtime: RuntimeContext,
    model_filename: str,
) -> asyncio.Lock:
    """Return a dedicated lock for one TradingBot model export."""
    lock_key = f"{runtime.identity.key}:{model_filename.casefold()}"

    lock = EXPORT_LOCKS.get(lock_key)

    if lock is None:
        lock = asyncio.Lock()
        EXPORT_LOCKS[lock_key] = lock

    return lock


# ============================================================================
# EXPORT DOWNLOAD FILE MANAGEMENT
# ============================================================================

def _remove_export_download_file(path: Path) -> None:
    """Remove a temporary export file and its empty directories."""
    try:
        path.unlink(missing_ok=True)

    except OSError as error:
        LOGGER.warning(
            "Could not remove temporary export file %s: %s",
            path.name,
            error,
        )

    for directory in (
        path.parent,
        path.parent.parent,
    ):
        try:
            directory.rmdir()

        except OSError:
            pass


def _purge_expired_export_downloads() -> None:
    """Remove expired download tokens and their temporary files."""
    current_time = time.time()

    for token, record in list(EXPORT_DOWNLOAD_TOKENS.items()):
        expires_at = float(record.get("expires_at", 0))

        if expires_at <= current_time:
            EXPORT_DOWNLOAD_TOKENS.pop(token, None)

            _remove_export_download_file(
                Path(record["path"])
            )


def _register_export_download(path: Path) -> str:
    """Create a short-lived, single-use download token."""
    candidate = Path(path)

    if candidate.is_symlink() or not candidate.is_file():
        raise FileNotFoundError(
            "The requested export file is unavailable."
        )

    resolved_path = candidate.resolve(strict=True)

    token = secrets.token_urlsafe(32)

    EXPORT_DOWNLOAD_TOKENS[token] = {
        "path": str(resolved_path),
        "filename": resolved_path.name,
        "expires_at": (
            time.time() + EXPORT_DOWNLOAD_TTL_SECONDS
        ),
    }

    return token


# ============================================================================
# EXPORT PROGRESS COMMUNICATION
# ============================================================================

def _build_export_progress_callback(
    websocket: WebSocket,
    runtime: RuntimeContext,
    model_filename: str,
) -> Callable[[Any, Any], None]:
    """Forward export progress from the worker thread to the WebSocket."""
    loop = asyncio.get_running_loop()

    last_progress = -1
    last_phase = None

    async def send_progress(
        progress: int,
        phase: str,
    ) -> None:
        payload = {
            "type": "export_progress",
            "model_filename": model_filename,
            "market": runtime.market,
            "export_progress": progress,
            "phase": phase,
        }

        await websocket.send_text(
            _json_dumps(payload)
        )

    def report_progress(
        progress: Any,
        phase: Any = "",
    ) -> None:
        nonlocal last_progress, last_phase

        try:
            numeric_progress = int(round(float(progress)))

        except (TypeError, ValueError, OverflowError):
            LOGGER.warning(
                "Invalid export progress received for %s.",
                model_filename,
            )
            return

        numeric_progress = max(
            last_progress,
            max(0, min(99, numeric_progress)),
        )

        phase_name = str(phase or "").strip()

        if (
            numeric_progress == last_progress
            and phase_name == last_phase
        ):
            return

        last_progress = numeric_progress
        last_phase = phase_name

        try:
            future = asyncio.run_coroutine_threadsafe(
                send_progress(
                    numeric_progress,
                    phase_name,
                ),
                loop,
            )

            future.result(timeout=10)

        except Exception as error:
            LOGGER.debug(
                "Could not send export progress for %s: %s",
                model_filename,
                error,
            )

    return report_progress


# ============================================================================
# MODEL EXPORT
# ============================================================================

def _get_active_model_operation(
    runtime: RuntimeContext,
) -> Optional[str]:
    """Return the currently active model operation, if any."""
    if __package__:
        from .tasks import _active_model_operation
    else:
        from tasks import _active_model_operation

    return _active_model_operation(runtime)


async def handle_model_export(
    websocket: WebSocket,
    runtime: RuntimeContext,
    message: Dict[str, Any],
) -> RuntimeContext:
    """Export one selected model and send the result to the WebSocket."""
    selected_filename: Optional[str] = None

    try:
        requested_filename = (
            message.get("model_filename")
            or message.get("filename")
        )

        selected_filename = _resolve_testing_model_filename(
            runtime,
            requested_filename,
        )

        LOGGER.info(
            "MODEL EXPORT STARTED | runtime=%s | market=%s | model=%s",
            runtime.key,
            runtime.market,
            selected_filename,
        )

        active_operation = _get_active_model_operation(runtime)

        if active_operation is not None:
            raise RuntimeError(
                f"Model export is unavailable while "
                f"{active_operation} is running."
            )

        ai_api = model_service.ai

        if (
            ai_api is None
            or not callable(getattr(ai_api, "export_model", None))
        ):
            raise model_service.AIIntegrationPending(
                "ai.py does not expose export_model(). "
                "Check the export module registration."
            )

        async with _get_export_lock(
            runtime,
            selected_filename,
        ):
            _purge_expired_export_downloads()

            output_root: Optional[Path] = None

            if WEB_MODE:
                client_paths = ensure_client_directories(
                    runtime.identity
                )

                protected_directories = (
                    Path(client_paths.customer_root),
                    Path(client_paths.market_root),
                    Path(client_paths.strategy_root),
                    Path(client_paths.tradingbot_root),
                )

                if any(
                    directory.is_symlink()
                    for directory in protected_directories
                ):
                    raise RuntimeError(
                        "Symbolic-link export directories are not allowed."
                    )

                customer_root = protected_directories[0].resolve()
                tradingbot_root = protected_directories[-1]

                tradingbot_root.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                expected_root = (
                    customer_root
                    / runtime.identity.market
                    / runtime.identity.strategy_id
                    / runtime.identity.tradingbot_id
                )

                if tradingbot_root.resolve() != expected_root.resolve():
                    raise RuntimeError(
                        "The export directory does not match "
                        "the authenticated TradingBot."
                    )

                export_parent = tradingbot_root / "EXPORTS"

                if export_parent.is_symlink():
                    raise RuntimeError(
                        "Symbolic-link export directories are not allowed."
                    )

                export_parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                output_root = (
                    export_parent / uuid.uuid4().hex
                )

                if output_root.exists() or output_root.is_symlink():
                    raise RuntimeError(
                        "The temporary export directory already exists."
                    )

            progress_callback = _build_export_progress_callback(
                websocket,
                runtime,
                selected_filename,
            )

            export_result = await asyncio.to_thread(
                ai_api.export_model,
                runtime.market,
                selected_filename,
                identity=runtime.identity,
                output_root=output_root,
                progress_callback=progress_callback,
            )

        if (
            not isinstance(export_result, dict)
            or not export_result.get("success")
        ):
            raise RuntimeError(
                "The model export returned an invalid result."
            )

        export_payload = {
            "market": export_result["market"],
            "model_filename": export_result["model_filename"],
            "onnx_filename": Path(
                export_result["onnx_path"]
            ).name,
            "configuration_filename": Path(
                export_result["configuration_path"]
            ).name,
            "manual_filename": Path(
                export_result["manual_path"]
            ).name,
            "feature_count": export_result["feature_count"],
            "opset_version": export_result["opset_version"],
            "validation": export_result["validation"],
        }

        if WEB_MODE:
            onnx_token = _register_export_download(
                Path(export_result["onnx_path"])
            )

            configuration_token = _register_export_download(
                Path(export_result["configuration_path"])
            )

            manual_token = _register_export_download(
                Path(export_result["manual_path"])
            )

            export_payload["downloads"] = {
                "onnx": (
                    f"/api/export-download/{onnx_token}"
                ),
                "configuration": (
                    f"/api/export-download/{configuration_token}"
                ),
                "manual": (
                    f"/api/export-download/{manual_token}"
                ),
            }

            export_payload["download_expires_in"] = (
                EXPORT_DOWNLOAD_TTL_SECONDS
            )

        else:
            export_payload["output_directory"] = (
                export_result["output_directory"]
            )

        LOGGER.info(
            "MODEL EXPORT COMPLETED | runtime=%s | market=%s | "
            "model=%s | onnx=%s | configuration=%s | manual=%s",
            runtime.key,
            runtime.market,
            selected_filename,
            Path(export_result["onnx_path"]).name,
            Path(export_result["configuration_path"]).name,
            Path(export_result["manual_path"]).name,
        )

        response = snapshot(runtime)

        response["type"] = "export_result"
        response["success"] = True
        response["export"] = export_payload
        response["error"] = None

    except Exception as error:
        LOGGER.exception(
            "MODEL EXPORT FAILED | runtime=%s | market=%s | model=%s",
            runtime.key,
            runtime.market,
            selected_filename or "UNKNOWN",
        )

        response = snapshot(runtime)

        response["type"] = "export_result"
        response["success"] = False
        response["error"] = str(error)

    await websocket.send_text(
        _json_dumps(response)
    )

    return runtime


# ============================================================================
# EXPORT DOWNLOAD ENDPOINT
# ============================================================================

async def download_export_file(token: str):
    """Serve one temporary export file through a single-use token."""
    _purge_expired_export_downloads()

    record = EXPORT_DOWNLOAD_TOKENS.pop(token, None)

    if record is None:
        LOGGER.warning(
            "EXPORT DOWNLOAD REJECTED | reason=invalid_or_expired_token"
        )

        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "error": "The export download link is invalid or expired.",
            },
        )

    export_path = Path(record["path"])

    if export_path.is_symlink() or not export_path.is_file():
        LOGGER.warning(
            "EXPORT DOWNLOAD FAILED | file=%s | reason=file_unavailable",
            record["filename"],
        )

        _remove_export_download_file(export_path)

        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "error": "The requested export file is unavailable.",
            },
        )

    LOGGER.info(
        "EXPORT DOWNLOAD SERVED | file=%s",
        record["filename"],
    )

    return FileResponse(
        export_path,
        filename=record["filename"],
        headers={
            "Cache-Control": "no-store",
        },
        background=BackgroundTask(
            _remove_export_download_file,
            export_path,
        ),
    )