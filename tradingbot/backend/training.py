
# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import copy
import hashlib

from pathlib import Path
from typing import Any, Dict, Optional


# ============================================================================
# CONFIGURATION IMPORTS
# ============================================================================

if __package__:
    from .config import (
        AUTONOMOUS_MODEL_TARGET_SCHEMA,
        LOGGER,
    )
else:
    from config import (
        AUTONOMOUS_MODEL_TARGET_SCHEMA,
        LOGGER,
    )


# ============================================================================
# CLIENT IMPORTS
# ============================================================================

if __package__:
    from .client import (
        ensure_client_directories,
    )
else:
    from client import (
        ensure_client_directories,
    )


# ============================================================================
# RUNTIME IMPORTS
# ============================================================================

if __package__:
    from .runtime import RuntimeContext
else:
    from runtime import RuntimeContext


# ============================================================================
# MODEL IMPORTS
# ============================================================================

if __package__:
    from . import models as model_service
else:
    import models as model_service


# ============================================================================
# SNAPSHOT IMPORTS
# ============================================================================

if __package__:
    from .snapshots import (
        _invalidate_strategy_cache,
        broadcast_snapshot,
    )
else:
    from snapshots import (
        _invalidate_strategy_cache,
        broadcast_snapshot,
    )


# ============================================================================
# AI DATA PREPARATION
# ============================================================================

def _prepare_ai_data_for_runtime(
    runtime: RuntimeContext,
) -> Dict[str, Any]:
    """Prepare and store training data for one exact TradingBot identity."""

    ai = model_service.ai

    if ai is None:
        raise model_service.AIIntegrationPending(
            "The ai.py module could not be imported."
        )

    prepare_function = getattr(
        ai,
        "prepare_and_store_training_data",
        None,
    )

    if not callable(prepare_function):
        raise model_service.AIIntegrationPending(
            "ai.py does not expose prepare_and_store_training_data()."
        )

    bundle, stored_path = prepare_function(
        runtime.market,
        identity=runtime.identity,
    )

    validation = bundle.get("validation")

    if not isinstance(validation, dict):
        validation = ai.validate_training_data(bundle)

    report = bundle.get("report", {})

    return {
        "identity": runtime.identity.as_dict(),
        "bundle_status": bundle.get("status", "UNKNOWN"),
        "bundle_file": stored_path.name,
        "report": report,
        "validation": validation,
        "stored": stored_path.is_file(),
        "ready_for_next_stage": bool(
            report.get("ready_for_next_stage", False)
        ),
        "model_training_started": False,
    }


# ============================================================================
# AI TRAINING INTEGRATION
# ============================================================================

def _train_ai_for_runtime(
    runtime: RuntimeContext,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Call ai.py with identity and optional training progress reporting."""

    ai = model_service.ai

    if ai is None:
        raise model_service.AIIntegrationPending(
            "The ai.py module could not be imported."
        )

    identity_kwargs = model_service._identity_kwargs_for_ai(
        ai.train_market,
        runtime.identity,
    )

    if progress_callback is not None:

        try:
            parameters = __import__("inspect").signature(
                ai.train_market
            ).parameters

        except (TypeError, ValueError):
            parameters = {}

        if "progress_callback" in parameters:
            identity_kwargs["progress_callback"] = progress_callback

    return ai.train_market(
        runtime.market,
        **identity_kwargs,
    )


# ============================================================================
# METRICS REPORT
# ============================================================================

def _compact_metrics_report(
    report: Any,
) -> Dict[str, Any]:
    """Keep frontend reports concise while preserving the complete report internally."""

    if not isinstance(report, dict):
        return {}

    allowed = (
        "schema_version",
        "evaluation_id",
        "testing_run_id",
        "run_id",
        "model_version_id",
        "dataset_version_id",
        "scaler_version_id",
        "split",
        "sample_count",
        "trade_count",
        "metrics",
        "approval_gate",
        "calibration_status",
        "model_approval",
        "approval_blocked",
        "approval_blocking_reasons",
        "warnings",
        "persistence",
    )

    result = {
        key: copy.deepcopy(report[key])
        for key in allowed
        if key in report
    }

    result["status"] = "COMPLETED"

    return result


# ============================================================================
# MODEL VERSION RESOLUTION
# ============================================================================

def _resolve_model_version_for_runtime(
    runtime: RuntimeContext,
    requested_version_id: Optional[Any] = None,
) -> str:
    """Resolve an explicit, newly trained or active approved model version."""

    if (
        requested_version_id is not None
        and str(requested_version_id).strip()
    ):
        return str(requested_version_id).strip()

    session = runtime.current_session

    training_info = (
        session.last_training_info
        if isinstance(session.last_training_info, dict)
        else {}
    )

    model_section = training_info.get("model", {})

    if (
        isinstance(model_section, dict)
        and model_section.get("model_version_id")
    ):
        return str(model_section["model_version_id"])

    if training_info.get("model_version_id"):
        return str(training_info["model_version_id"])

    evaluation_info = getattr(
        session,
        "last_evaluation_info",
        {},
    )

    if (
        isinstance(evaluation_info, dict)
        and evaluation_info.get("model_version_id")
    ):
        return str(evaluation_info["model_version_id"])

    if runtime.ai_model_version:
        return str(runtime.ai_model_version)

    model_info = (
        session.model_info
        if isinstance(session.model_info, dict)
        else {}
    )

    if model_info.get("model_version_id"):
        return str(model_info["model_version_id"])

    raise RuntimeError(
        "No model version is available. Train a model "
        "or supply model_version_id."
    )


# ============================================================================
# TRAINING LOOP
# ============================================================================

async def training_loop(
    runtime: RuntimeContext,
) -> None:
    """Create a new DRAFT candidate without replacing the active approved model."""

    session = runtime.current_session

    session.running = True

    session.analysis_status = "training"

    session.analysis_phase = "training"

    session.analysis_started = True

    session.analysis_completed = False

    runtime.results_source = "model_training"

    # Preserve previous manual results when resetting the analysis state.

    runtime.manual_analysis.reset(
        preserve_results=True
    )

    runtime.set_training_progress(
        0,
        stage="Preparing dataset",
        message="Preparing training data...",
    )

    runtime.set_startup_progress(
        "Training model",
        70,
        f"Starting TP-before-SL training for {runtime.market}...",
    )

    session.last_evaluation_info = {}

    session.last_historical_test_info = {}

    session.__dict__.pop(
        "_spectline_last_evaluation_report",
        None,
    )

    session.__dict__.pop(
        "_spectline_last_testing_report",
        None,
    )

    await broadcast_snapshot(runtime)

    try:

        await asyncio.sleep(0)

        runtime.set_startup_progress(
            "Training model",
            82,
            "Building point-in-time dataset and fitting the train-only scaler...",
        )

        await broadcast_snapshot(runtime)

        loop = asyncio.get_running_loop()

        # Publish training progress to all connected frontend clients.

        async def publish_training_progress(
            progress: int,
            stage: str,
            message: str,
        ) -> None:

            runtime.set_training_progress(
                progress,
                stage=stage,
                message=message,
            )

            await broadcast_snapshot(runtime)

        def report_training_progress(
            progress: int,
            stage: str = "Training",
            message: str = "",
        ) -> None:

            future = asyncio.run_coroutine_threadsafe(
                publish_training_progress(
                    progress,
                    stage,
                    message,
                ),
                loop,
            )

            try:
                future.result()

            except Exception:
                LOGGER.exception(
                    "[TRAIN] Failed to publish progress update."
                )

        # Run the training pipeline outside the event loop.

        result = await asyncio.to_thread(
            _train_ai_for_runtime,
            runtime,
            report_training_progress,
        )

        if not isinstance(result, dict):
            raise RuntimeError(
                "The training pipeline returned an invalid result."
            )

        runtime.set_training_progress(
            99,
            stage="Finalizing",
            message="Validating and finalizing the trained model...",
        )

        await broadcast_snapshot(runtime)

        print(
            f"[TRAIN][DEBUG] Pipeline result type: {type(result).__name__}",
            flush=True,
        )

        model_section = result.get("model", {})

        training_section = result.get("training", {})

        # Validate the registered model candidate.

        if (
            not isinstance(model_section, dict)
            or not model_section.get("model_version_id")
        ):
            raise RuntimeError(
                "Training completed without registering a model version."
            )

        if str(
            model_section.get("status", "")
        ).upper() != "DRAFT":
            raise RuntimeError(
                "A newly trained model must remain in DRAFT state."
            )

        # Final candidates must be standalone .pth files directly inside MODELS.

        candidate_identity = model_section.get("identity")

        if candidate_identity != runtime.identity.as_dict():
            raise RuntimeError(
                "The trained candidate belongs to a different TradingBot identity."
            )

        model_paths = ensure_client_directories(
            runtime.identity
        )

        candidate_path_value = model_section.get("model_path")

        if not candidate_path_value:
            raise RuntimeError(
                "Training completed without returning the final .pth path."
            )

        candidate_path = (
            Path(str(candidate_path_value))
            .expanduser()
            .resolve()
        )

        expected_models_root = (
            Path(model_paths.models_root)
            .expanduser()
            .resolve()
        )

        if (
            candidate_path.parent != expected_models_root
            or candidate_path.suffix.lower() != ".pth"
        ):
            raise RuntimeError(
                "The final candidate must be a .pth file directly "
                "inside MODELS/<MARKET>."
            )

        if not candidate_path.is_file():
            raise FileNotFoundError(
                f"The final candidate .pth does not exist: {candidate_path}"
            )

        if (
            not isinstance(training_section, dict)
            or str(
                training_section.get("model_target_schema", "")
            ).upper() != AUTONOMOUS_MODEL_TARGET_SCHEMA
        ):
            raise RuntimeError(
                "The training result does not use "
                "the autonomous action/price target schema."
            )

        # Store the completed training result.

        session.last_training_info = copy.deepcopy(result)

        session.running = False

        session.analysis_status = "completed"

        session.analysis_phase = "training_completed_draft"

        session.analysis_completed = True

        runtime.set_training_progress(
            100,
            stage="Completed",
            message="Training completed successfully.",
        )

        runtime.set_startup_progress(
            "Draft model created",
            100,
            "Training completed. The new model is DRAFT and must pass "
            "evaluation and historical testing before approval.",
        )

        _invalidate_strategy_cache(runtime)

    except asyncio.CancelledError:

        session.running = False

        session.analysis_status = "paused"

        session.analysis_phase = "training_paused"

        session.analysis_completed = False

        runtime.set_startup_progress(
            "Training paused",
            100,
            "Training was cancelled.",
        )

        runtime.set_training_progress(
            runtime.training_progress,
            stage="Paused",
            message="Training was cancelled.",
        )

        raise

    except Exception as error:

        session.running = False

        session.analysis_status = "error"

        session.analysis_phase = "training_error"

        session.analysis_completed = False

        runtime.set_startup_progress(
            "Training error",
            100,
            str(error),
        )

        runtime.set_training_progress(
            runtime.training_progress,
            stage="Failed",
            message=str(error),
        )

        LOGGER.exception(
            "Training failed for %s",
            runtime.key,
        )

    finally:
        await broadcast_snapshot(runtime)


# ============================================================================
# EVALUATION LOOP
# ============================================================================

async def evaluation_loop(
    runtime: RuntimeContext,
    model_version_id: Optional[str] = None,
) -> None:
    """Evaluate one immutable DRAFT model on its linked held-out test split."""

    session = runtime.current_session

    session.running = True

    session.analysis_status = "evaluation"

    session.analysis_phase = "evaluation"

    session.analysis_started = True

    session.analysis_completed = False

    runtime.results_source = "model_evaluation"

    runtime.set_startup_progress(
        "Evaluating model",
        70,
        "Preparing independent test evaluation...",
    )

    await broadcast_snapshot(runtime)

    try:

        selected_version = _resolve_model_version_for_runtime(
            runtime,
            model_version_id,
        )

        ai = model_service.ai

        if (
            ai is None
            or not callable(
                getattr(ai, "evaluate_model_version", None)
            )
        ):
            raise model_service.AIIntegrationPending(
                "ai.py does not expose evaluate_model_version()."
            )

        report = await asyncio.to_thread(
            ai.evaluate_model_version,
            runtime.market,
            selected_version,
            identity=runtime.identity,
            split="test",
            approve_if_passed=False,
        )

        if not isinstance(report, dict):
            raise RuntimeError(
                "Evaluation returned an invalid report."
            )

        report_model_id = str(
            report.get("model_version_id", "")
        )

        if report_model_id != selected_version:
            raise RuntimeError(
                "Evaluation report references a different model version."
            )

        if report.get("identity") != runtime.identity.as_dict():
            raise RuntimeError(
                "Evaluation report belongs to a different TradingBot identity."
            )

        evaluation_artifact = report.get(
            "evaluation_artifact"
        )

        if (
            not isinstance(evaluation_artifact, dict)
            or evaluation_artifact.get("storage") != "RUNTIME"
            or evaluation_artifact.get("verified") is not True
        ):
            raise RuntimeError(
                "Evaluation report was not persisted and verified in RUNTIME."
            )

        evaluation_hash = str(
            evaluation_artifact.get("sha256", "")
        ).lower()

        if (
            len(evaluation_hash) != 64
            or any(
                character not in "0123456789abcdef"
                for character in evaluation_hash
            )
        ):
            raise RuntimeError(
                "Evaluation report has an invalid SHA-256 digest."
            )

        report_model_hash = str(
            report.get("model_artifact_sha256", "")
        ).lower()

        if (
            len(report_model_hash) != 64
            or any(
                character not in "0123456789abcdef"
                for character in report_model_hash
            )
        ):
            raise RuntimeError(
                "Evaluation report has no valid model artifact SHA-256 digest."
            )

        # Preserve the complete report for the approval process.

        session.__dict__["_spectline_last_evaluation_report"] = (
            copy.deepcopy(report)
        )

        session.last_evaluation_info = _compact_metrics_report(
            report
        )

        session.last_evaluation_info["model_version_id"] = (
            selected_version
        )

        gate = report.get(
            "approval_gate",
            {},
        )

        passed = (
            isinstance(gate, dict)
            and gate.get("passed") is True
            and gate.get("approval_eligible") is True
        )

        session.running = False

        session.analysis_status = "completed"

        session.analysis_phase = (
            "evaluation_passed"
            if passed
            else "evaluation_blocked"
        )

        session.analysis_completed = True

        runtime.set_startup_progress(
            "Evaluation complete",
            100,
            (
                "Held-out evaluation passed. Run historical testing, "
                "then explicitly approve the model."
                if passed
                else
                "Held-out evaluation did not pass the approval gate. "
                "The model remains DRAFT."
            ),
        )

    except asyncio.CancelledError:

        session.running = False

        session.analysis_status = "paused"

        session.analysis_phase = "evaluation_paused"

        session.analysis_completed = False

        runtime.set_startup_progress(
            "Evaluation paused",
            100,
            "Evaluation was cancelled.",
        )

        raise

    except Exception as error:

        session.running = False

        session.analysis_status = "error"

        session.analysis_phase = "evaluation_error"

        session.analysis_completed = False

        runtime.set_startup_progress(
            "Evaluation error",
            100,
            str(error),
        )

        LOGGER.exception(
            "Evaluation failed for %s",
            runtime.key,
        )

    finally:
        await broadcast_snapshot(runtime)
