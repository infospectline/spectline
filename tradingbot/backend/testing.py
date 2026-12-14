# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import copy
import inspect
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

if __package__:
    from . import models as model_service
    from . import setups as setup_storage
    from . import trading as trading_engine
    from .client import ensure_client_directories
    from .config import (
        AUTONOMOUS_MODEL_FORMAT_VERSION,
        AUTONOMOUS_MODEL_TARGET_SCHEMA,
        LOGGER,
        TRADING_CONFIG,
    )
    from .markets import _load_runtime_chart
    from .runtime import DEFAULT_LAST_MODEL_ENTRY_INDEX, RuntimeContext
    from .snapshots import (
        _build_ai_result_summary,
        broadcast_snapshot,
    )
    from .training import (
        _compact_metrics_report,
        _resolve_model_version_for_runtime,
    )
else:
    import models as model_service
    import setups as setup_storage
    import trading as trading_engine
    from client import ensure_client_directories
    from config import (
        AUTONOMOUS_MODEL_FORMAT_VERSION,
        AUTONOMOUS_MODEL_TARGET_SCHEMA,
        LOGGER,
        TRADING_CONFIG,
    )
    from markets import _load_runtime_chart
    from runtime import DEFAULT_LAST_MODEL_ENTRY_INDEX, RuntimeContext
    from snapshots import (
        _build_ai_result_summary,
        broadcast_snapshot,
    )
    from training import (
        _compact_metrics_report,
        _resolve_model_version_for_runtime,
    )


# ============================================================================
# TESTING MODEL HELPERS
# ============================================================================

def _resolve_testing_model_filename(
    runtime: RuntimeContext,
    requested: Any = None,
) -> str:
    """Resolve one selected model file from the active market's MODELS directory."""
    selected = requested

    if selected is None:
        state = runtime.testing_analysis
        selected = (
            getattr(state, "selected_model_filename", None)
            or getattr(state, "selected_model", None)
        )

    return model_service._safe_model_filename(runtime, selected)


def _load_testing_model(
    runtime: RuntimeContext,
    model_filename: str,
) -> Tuple[Any, Any, Dict[str, Any], Dict[str, Any]]:
    """Load one exact model for offline testing without requiring approval."""
    ai_api = model_service.ai

    if ai_api is None or not callable(getattr(ai_api, "load_model", None)):
        raise model_service.AIIntegrationPending(
            "ai.py does not expose load_model()."
        )

    filename = model_service._safe_model_filename(
        runtime,
        model_filename,
    )

    try:
        parameters = inspect.signature(ai_api.load_model).parameters
    except (TypeError, ValueError) as error:
        raise model_service.AIIntegrationPending(
            "Cannot inspect ai.load_model() signature."
        ) from error

    if (
        "model_filename" not in parameters
        or "require_approved" not in parameters
    ):
        raise model_service.AIIntegrationPending(
            "ai.load_model() must support exact model_filename "
            "and require_approved selection."
        )

    model, scaler, metadata = ai_api.load_model(
        runtime.market,
        identity=runtime.identity,
        model_filename=filename,
        require_approved=False,
    )

    verified = model_service._verify_testing_model_metadata(
        metadata,
        runtime.identity,
        expected_model_filename=filename,
    )

    if model is None or scaler is None:
        raise RuntimeError(
            "The selected .pth did not restore both the model "
            "and its embedded scaler."
        )

    return model, scaler, metadata, verified


def _attach_testing_run_id(
    runtime: RuntimeContext,
    model_filename: str,
    run_id: str,
) -> None:
    """Attach the active run identifier to newly created or updated AI archive records."""
    state = runtime.testing_analysis

    archive_builder = getattr(
        trading_engine,
        "_build_setup_archive_record",
        None,
    )

    for trade in list(state.current_trades):
        if not isinstance(trade, dict):
            continue

        setup_snapshot = trade.get("setup_snapshot")

        already_tagged = (
            trade.get("run_id") == run_id
            and (
                not isinstance(setup_snapshot, dict)
                or setup_snapshot.get("run_id") == run_id
            )
        )

        if already_tagged:
            continue

        trade["run_id"] = run_id

        if isinstance(setup_snapshot, dict):
            setup_snapshot["run_id"] = run_id

        if not callable(archive_builder):
            continue

        record = archive_builder(trade)
        record["run_id"] = run_id

        saved = setup_storage.save_ai_setup(
            runtime.identity,
            model_filename,
            record,
            run_id=run_id,
        )

        if isinstance(saved, dict) and saved.get("id") is not None:
            trade["id"] = int(saved["id"])

            if isinstance(setup_snapshot, dict):
                setup_snapshot["id"] = int(saved["id"])


# ============================================================================
# TESTING RESULTS
# ============================================================================

def _build_testing_results(runtime: RuntimeContext) -> Dict[str, Any]:
    """Build independent AI result-bar metrics from the current replay trades."""
    return _build_ai_result_summary(runtime)


# ============================================================================
# AUTONOMOUS CHART TESTING
# ============================================================================

async def testing_loop(
    runtime: RuntimeContext,
    model_filename: Optional[str] = None,
) -> None:
    """Run the selected autonomous model over the loaded chart one candle at a time."""
    session = runtime.current_session
    state = runtime.testing_analysis

    previous_trading_enabled = session.trading_enabled

    try:
        selected_filename = _resolve_testing_model_filename(
            runtime,
            model_filename,
        )

        runtime.select_testing_model(selected_filename)

        ai_api = model_service.ai

        if ai_api is None:
            raise model_service.AIIntegrationPending(
                "The ai.py module could not be imported."
            )

        model, scaler, metadata, verified = await asyncio.to_thread(
            _load_testing_model,
            runtime,
            selected_filename,
        )

        candles = runtime.get_chart_data()

        if len(candles) < 2:
            await _load_runtime_chart(runtime)
            candles = runtime.get_chart_data()

        if len(candles) < 2:
            raise RuntimeError(
                "At least two chart candles are required for autonomous TESTING."
            )

        if not callable(
            getattr(ai_api, "load_all_market_candles", None)
        ):
            raise model_service.AIIntegrationPending(
                "ai.py does not expose load_all_market_candles()."
            )

        market_candles = await asyncio.to_thread(
            ai_api.load_all_market_candles,
            runtime.market,
            identity=runtime.identity,
        )

        if (
            not isinstance(market_candles, dict)
            or not any(market_candles.values())
        ):
            load_for_timeframes = getattr(
                ai_api,
                "load_candles_for_timeframes",
                None,
            )

            if callable(load_for_timeframes):
                timeframe_list = list(
                    getattr(
                        ai_api,
                        "SUPPORTED_TIMEFRAMES",
                        (runtime.active_timeframe,),
                    )
                )

                market_candles = await asyncio.to_thread(
                    load_for_timeframes,
                    runtime.market,
                    timeframe_list,
                    identity=runtime.identity,
                )
            else:
                market_candles = {}

        if (
            not isinstance(market_candles, dict)
            or not any(market_candles.values())
        ):
            active_timeframe = str(
                runtime.active_timeframe
            ).strip().upper()

            market_candles = {
                active_timeframe: list(candles),
            }

            LOGGER.warning(
                "No supplemental candle archives were found for %s; "
                "TESTING will use the active %s chart (%d candles).",
                runtime.market,
                active_timeframe,
                len(candles),
            )

        LOGGER.info(
            "AI TESTING chart source ready: market=%s timeframe=%s candles=%d",
            runtime.market,
            str(runtime.active_timeframe).strip().upper(),
            len(candles),
        )

        model_version_id = (
            str(metadata.get("model_version_id") or "").strip()
            or None
        )

        version_record = metadata.get("version_record") or {}

        model_version_status = str(
            metadata.get("model_version_status")
            or version_record.get("status", "DRAFT")
        ).upper()

        checkpoint = copy.deepcopy(metadata)
        checkpoint["model_path"] = str(verified["model_path"])
        checkpoint["model_filename"] = selected_filename
        checkpoint["model_file_sha256"] = verified["model_file_sha256"]
        checkpoint["model_version_status"] = model_version_status

        runtime.set_ai_artifacts(
            model,
            scaler,
            checkpoint,
            market_candles,
            model_version=model_version_id,
            scaler_version=metadata.get("scaler_version_id"),
            dataset_version=metadata.get("dataset_version_id"),
        )

        run_id = uuid.uuid4().hex

        runtime.start_testing_analysis(
            len(candles),
            model_filename=selected_filename,
            model_version=model_version_id,
            run_id=run_id,
        )

        session.current_index = 0
        session.last_model_entry_index = DEFAULT_LAST_MODEL_ENTRY_INDEX
        session.cached_strategy_levels = []
        session.last_level_calculation_index = -1
        session.running = True
        session.analysis_status = "testing"
        session.analysis_phase = "autonomous_backtest"
        session.analysis_started = True
        session.analysis_completed = False
        session.trading_enabled = True

        runtime.results_source = "testing"

        runtime.update_testing_progress(
            0,
            len(candles),
            message="Loading...",
        )

        runtime.set_startup_progress(
            "ANALYSIS",
            0,
            "",
        )

        LOGGER.info(
            "AI ANALYSIS started: market=%s timeframe=%s model=%s candles=%d",
            runtime.market,
            runtime.active_timeframe,
            selected_filename,
            len(candles),
        )

        await broadcast_snapshot(runtime)

        last_reported_progress = -1
        last_saved_trade_count = 0
        total = len(candles)

        while session.current_index < total - 1:
            await asyncio.to_thread(
                trading_engine.step_testing,
                runtime,
                ai_api=ai_api,
                config=TRADING_CONFIG,
                model_filename=selected_filename,
                model_version_id=model_version_id,
                require_approved=False,
            )

            progress = runtime.update_testing_progress(
                session.current_index,
                total,
                message="Loading...",
            )

            await asyncio.to_thread(
                _attach_testing_run_id,
                runtime,
                selected_filename,
                run_id,
            )

            trade_count = len(state.current_trades)

            if (
                progress != last_reported_progress
                or trade_count != last_saved_trade_count
            ):
                LOGGER.info(
                    "AI ANALYSIS progress: market=%s timeframe=%s "
                    "model=%s progress=%d%% candles=%d/%d trades=%d",
                    runtime.market,
                    runtime.active_timeframe,
                    selected_filename,
                    progress,
                    session.current_index + 1,
                    total,
                    trade_count,
                )

                runtime.set_startup_progress(
                    "ANALYSIS",
                    progress,
                    "",
                )

                await broadcast_snapshot(runtime)

                last_reported_progress = progress
                last_saved_trade_count = trade_count

            if session.current_index % 25 == 0:
                await asyncio.sleep(0)

        results = _build_testing_results(runtime)

        results["model_filename"] = selected_filename
        results["model_version_id"] = model_version_id
        results["model_file_sha256"] = verified["model_file_sha256"]
        results["model_target_schema"] = AUTONOMOUS_MODEL_TARGET_SCHEMA
        results["model_format_version"] = AUTONOMOUS_MODEL_FORMAT_VERSION
        results["run_id"] = run_id
        results["testing_mode"] = "AUTONOMOUS_CHART_CANDLE_REPLAY"
        results["future_candles_used_for_decisions"] = False
        results["message"] = ""

        runtime.complete_testing_analysis(results)

        session.running = False
        session.analysis_status = "completed"
        session.analysis_phase = "autonomous_backtest_completed"
        session.analysis_started = True
        session.analysis_completed = True

        runtime.set_startup_progress(
            "ANALYSIS",
            100,
            "",
        )

        LOGGER.info(
            "AI chart TESTING completed for %s model=%s run=%s trades=%d",
            runtime.key,
            selected_filename,
            run_id,
            len(state.current_trades),
        )

    except asyncio.CancelledError:
        session.running = False
        session.analysis_status = "paused"
        session.analysis_phase = "autonomous_backtest_paused"
        session.analysis_completed = False

        runtime.pause_testing_analysis("")

        runtime.set_startup_progress(
            "ANALYSIS",
            state.progress,
            "",
        )

        LOGGER.info(
            "AI ANALYSIS cancelled for %s at %d%%",
            runtime.key,
            state.progress,
        )

        raise

    except Exception:
        session.running = False
        session.analysis_status = "error"
        session.analysis_phase = "autonomous_backtest_error"
        session.analysis_completed = False

        runtime.fail_testing_analysis("")

        runtime.set_startup_progress(
            "ANALYSIS",
            state.progress,
            "",
        )

        LOGGER.exception(
            "AI ANALYSIS failed for %s market=%s timeframe=%s",
            runtime.key,
            runtime.market,
            runtime.active_timeframe,
        )

    finally:
        session.trading_enabled = previous_trading_enabled
        session.running = False

        await broadcast_snapshot(runtime)


# ============================================================================
# HISTORICAL MODEL TESTING
# ============================================================================

async def historical_testing_loop(
    runtime: RuntimeContext,
    model_version_id: Optional[str] = None,
) -> None:
    """Run the immutable historical test for one explicit model version."""
    session = runtime.current_session

    session.running = True
    session.analysis_status = "testing"
    session.analysis_phase = "historical_testing"
    session.analysis_started = True
    session.analysis_completed = False

    runtime.results_source = "historical_model_test"

    runtime.set_startup_progress(
        "Historical model test",
        70,
        "Loading the selected immutable model and test split...",
    )

    await broadcast_snapshot(runtime)

    try:
        selected_version = _resolve_model_version_for_runtime(
            runtime,
            model_version_id,
        )

        ai_api = model_service.ai

        if (
            ai_api is None
            or not callable(
                getattr(ai_api, "run_model_version_test", None)
            )
        ):
            raise model_service.AIIntegrationPending(
                "ai.py does not expose run_model_version_test()."
            )

        report = await asyncio.to_thread(
            ai_api.run_model_version_test,
            runtime.market,
            selected_version,
            identity=runtime.identity,
            persist=True,
        )

        if not isinstance(report, dict):
            raise RuntimeError(
                "Historical testing returned an invalid report."
            )

        if str(report.get("model_version_id", "")) != selected_version:
            raise RuntimeError(
                "Historical test report references a different model version."
            )

        if report.get("identity") != runtime.identity.as_dict():
            raise RuntimeError(
                "Historical test report belongs to a different TradingBot identity."
            )

        if (
            report.get("split") != "test"
            or report.get("testing_mode")
            != "FROZEN_MODEL_CHRONOLOGICAL_FORWARD_TEST"
        ):
            raise RuntimeError(
                "Historical test report is not an independent chronological test."
            )

        persistence = report.get("persistence", {})

        if (
            not isinstance(persistence, dict)
            or persistence.get("persisted") is not True
        ):
            raise RuntimeError(
                "Historical test report was not persisted."
            )

        persisted_report_path = (
            Path(
                str(persistence.get("report_path", ""))
            )
            .expanduser()
            .resolve()
        )

        runtime_root = (
            Path(
                ensure_client_directories(runtime.identity).runtime_root
            )
            .expanduser()
            .resolve()
        )

        expected_test_root = (
            runtime_root / "HISTORICAL_TESTS"
        ).resolve()

        try:
            persisted_report_path.relative_to(expected_test_root)
        except ValueError as error:
            raise RuntimeError(
                "Historical test report is outside RUNTIME/HISTORICAL_TESTS."
            ) from error

        if not persisted_report_path.is_file():
            raise FileNotFoundError(
                "Persisted historical test report is missing."
            )

        session.__dict__["_spectline_last_testing_report"] = (
            copy.deepcopy(report)
        )

        session.last_historical_test_info = _compact_metrics_report(
            report
        )

        session.last_historical_test_info[
            "model_version_id"
        ] = selected_version

        session.running = False
        session.analysis_status = "completed"
        session.analysis_phase = "historical_testing_completed"
        session.analysis_completed = True

        runtime.set_startup_progress(
            "Historical test complete",
            100,
            "Historical test report was stored. "
            "The model remains DRAFT until the separate approval action.",
        )

    except asyncio.CancelledError:
        session.running = False
        session.analysis_status = "paused"
        session.analysis_phase = "historical_testing_paused"
        session.analysis_completed = False

        runtime.set_startup_progress(
            "Historical test paused",
            100,
            "Historical testing was cancelled.",
        )

        raise

    except Exception as error:
        session.running = False
        session.analysis_status = "error"
        session.analysis_phase = "historical_testing_error"
        session.analysis_completed = False

        runtime.set_startup_progress(
            "Historical test error",
            100,
            str(error),
        )

        LOGGER.exception(
            "Historical testing failed for %s",
            runtime.key,
        )

    finally:
        await broadcast_snapshot(runtime)