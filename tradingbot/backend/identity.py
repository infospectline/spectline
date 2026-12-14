
# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil

from pathlib import Path
from typing import Any, Dict, Optional


# ============================================================================
# CONFIGURATION IMPORTS
# ============================================================================

if __package__:
    from .config import (
        DEFAULT_TIMEFRAME,
        LEARNING_ARCHIVE_LOCKS,
        LOGGER,
        RUNTIME_REGISTRY,
        WEB_MODE,
    )
else:
    from config import (
        DEFAULT_TIMEFRAME,
        LEARNING_ARCHIVE_LOCKS,
        LOGGER,
        RUNTIME_REGISTRY,
        WEB_MODE,
    )


# ============================================================================
# CLIENT IMPORTS
# ============================================================================

if __package__:
    from .client import (
        ClientIdentity,
        ensure_client_directories,
        resolve_identity,
    )
else:
    from client import (
        ClientIdentity,
        ensure_client_directories,
        resolve_identity,
    )


# ============================================================================
# RUNTIME IMPORTS
# ============================================================================

if __package__:
    from .runtime import RuntimeContext
else:
    from runtime import RuntimeContext


# ============================================================================
# WEB MODE IMPORTS
# ============================================================================

if __package__:
    from .webmode import (
        AuthenticationError,
        VerifiedTradingBotClaims,
        ticket_identity_for_market,
    )
else:
    from webmode import (
        AuthenticationError,
        VerifiedTradingBotClaims,
        ticket_identity_for_market,
    )


# ============================================================================
# IDENTITY RESOLUTION
# ============================================================================

def _identity_for_market(
    market: str,
    claims: Optional[VerifiedTradingBotClaims],
    current_identity: Optional[ClientIdentity] = None,
) -> ClientIdentity:
    """Create a market-specific identity from trusted connection claims."""

    if claims is not None:
        return ticket_identity_for_market(claims, market)

    if WEB_MODE:
        raise AuthenticationError(
            "Verified customer claims are required in WEB_MODE."
        )

    if current_identity is not None:
        return resolve_identity(
            market=market,
            user_id=current_identity.user_id,
            strategy_id=current_identity.strategy_id,
            tradingbot_id=current_identity.tradingbot_id,
        )

    return resolve_identity(market=market)


# ============================================================================
# RUNTIME RESOLUTION
# ============================================================================

def _get_or_create_runtime(
    identity: ClientIdentity,
    timeframe: str = DEFAULT_TIMEFRAME,
) -> RuntimeContext:

    runtime = RUNTIME_REGISTRY.get_or_create(
        identity,
        timeframe,
    )

    ensure_client_directories(identity)

    return runtime


# ============================================================================
# RUNTIME CLEANUP
# ============================================================================

def _cleanup_runtime_directory(
    runtime: RuntimeContext,
    *,
    expected_model_version_id: str,
) -> Dict[str, Any]:
    """Remove RUNTIME only after a signed .pth reload succeeds with RUNTIME absent.

    PC and WEB runtime roots are market-scoped, not TradingBot-scoped. If another
    registered TradingBot shares the same root, cleanup is deliberately deferred
    so its in-progress or pending training/evaluation data is not destroyed.
    """

    if runtime.ai_model is None or runtime.ai_scaler is None:
        return {
            "success": False,
            "skipped": True,
            "reason": "No active model and scaler are loaded.",
        }

    paths = ensure_client_directories(runtime.identity)

    raw_models_root = Path(paths.models_root).expanduser()
    raw_runtime_root = Path(paths.runtime_root).expanduser()

    if raw_runtime_root.is_symlink():
        return {
            "success": False,
            "skipped": True,
            "reason": "RUNTIME is a symbolic link.",
        }

    models_root = raw_models_root.resolve()
    runtime_dir = raw_runtime_root.resolve()

    expected_runtime_parent = models_root

    if (
        runtime_dir.name != "RUNTIME"
        or runtime_dir.parent != expected_runtime_parent
    ):
        return {
            "success": False,
            "skipped": True,
            "reason": (
                "Resolved RUNTIME path is not the expected "
                "MODELS/<MARKET>/RUNTIME directory."
            ),
        }

    # Import model verification helpers only when cleanup is requested.
    # This avoids circular imports between identity and models modules.

    if __package__:
        from .models import (
            _load_approved_model_without_runtime,
            _verify_approved_model_metadata,
        )
    else:
        from models import (
            _load_approved_model_without_runtime,
            _verify_approved_model_metadata,
        )

    try:
        loaded_model = _verify_approved_model_metadata(
            runtime.ai_checkpoint,
            runtime.identity,
            expected_model_version_id=expected_model_version_id,
            expected_models_root=models_root,
        )

    except Exception as error:
        return {
            "success": False,
            "skipped": True,
            "reason": (
                "The active .pth approval could not be re-verified: "
                f"{error}"
            ),
        }

    if str(runtime.ai_model_version or "") != str(expected_model_version_id):
        return {
            "success": False,
            "skipped": True,
            "reason": (
                "The active in-memory model does not match "
                "the approved model version."
            ),
        }

    # One RUNTIME directory is shared by every identity that maps to the same
    # customer/market (WEB) or market (PC). Never erase it while another bot
    # context is registered against that same path.

    for other_runtime in RUNTIME_REGISTRY.list_runtimes():

        if other_runtime.identity.key == runtime.identity.key:
            continue

        try:
            other_paths = ensure_client_directories(
                other_runtime.identity
            )

            other_runtime_root = (
                Path(other_paths.runtime_root)
                .expanduser()
                .resolve()
            )

        except Exception:
            return {
                "success": False,
                "skipped": True,
                "reason": (
                    "Could not establish that other TradingBot "
                    "runtime storage is separate."
                ),
            }

        if other_runtime_root == runtime_dir:
            return {
                "success": False,
                "skipped": True,
                "reason": (
                    "RUNTIME is shared with another registered "
                    "TradingBot. Cleanup was deferred to protect "
                    "its temporary data."
                ),
            }

    # Prevent cleanup while any runtime operation is active.

    for task_name in (
        "training",
        "evaluation",
        "historical_test",
        "testing",
        "manual_analysis",
    ):
        task = runtime.get_task(task_name)

        if task is not None and not task.done():
            return {
                "success": False,
                "skipped": True,
                "reason": f"Task {task_name!r} is still active.",
            }

    if not runtime_dir.exists():
        return {
            "success": True,
            "already_clean": True,
            "model_version_id": expected_model_version_id,
        }

    # Create an identity-specific recovery directory.

    identity_digest = hashlib.sha256(
        "|".join(runtime.identity.key).encode("utf-8")
    ).hexdigest()[:16]

    backup_dir = runtime_dir.with_name(
        f".RUNTIME.cleanup-{identity_digest}"
    )

    if backup_dir.exists():
        return {
            "success": False,
            "skipped": True,
            "reason": (
                "A previous RUNTIME cleanup recovery "
                "directory already exists."
            ),
        }

    try:
        # Hide the runtime directory before attempting model reload.

        os.replace(
            runtime_dir,
            backup_dir,
        )

        reloaded_model, reloaded_scaler, reloaded_metadata = (
            _load_approved_model_without_runtime(
                runtime,
                expected_model_version_id,
                models_root,
            )
        )

        if (
            not isinstance(runtime.ai_market_candles, dict)
            or not runtime.ai_market_candles
        ):
            raise RuntimeError(
                "Market candles are unavailable to restore the active "
                "runtime after the .pth reload."
            )

        runtime.set_ai_artifacts(
            reloaded_model,
            reloaded_scaler,
            reloaded_metadata,
            runtime.ai_market_candles,
            model_version=reloaded_metadata.get("model_version_id"),
            scaler_version=reloaded_metadata.get("scaler_version_id"),
            dataset_version=reloaded_metadata.get("dataset_version_id"),
        )

        # Remove temporary files only after successful model reload.

        shutil.rmtree(backup_dir)

        return {
            "success": True,
            "already_clean": False,
            "model_version_id": expected_model_version_id,
            "model_path": str(loaded_model["model_path"]),
            "runtime_independent_reload_verified": True,
            "removed": True,
        }

    except Exception as error:

        # Restore the original directory if cleanup fails.

        try:
            if backup_dir.exists() and not runtime_dir.exists():
                os.replace(
                    backup_dir,
                    runtime_dir,
                )

        except OSError as restore_error:
            LOGGER.exception(
                "[RUNTIME] Failed to restore %s after cleanup error: %s",
                backup_dir,
                restore_error,
            )

        LOGGER.exception(
            "[RUNTIME] Cleanup aborted for %s: %s",
            runtime.identity.key,
            error,
        )

        return {
            "success": False,
            "skipped": False,
            "reason": str(error),
            "runtime_restored": runtime_dir.exists(),
            "recovery_directory": (
                str(backup_dir)
                if backup_dir.exists()
                else None
            ),
        }


# ============================================================================
# LEARNING ARCHIVE LOCK
# ============================================================================

def _learning_archive_lock(
    runtime: RuntimeContext,
) -> asyncio.Lock:

    key = runtime.identity.key

    lock = LEARNING_ARCHIVE_LOCKS.get(key)

    if lock is None:
        lock = asyncio.Lock()
        LEARNING_ARCHIVE_LOCKS[key] = lock

    return lock
