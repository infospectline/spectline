
# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import copy
import hashlib
import inspect

from pathlib import Path
from typing import Any, Dict, Optional, Tuple


# ============================================================================
# CONFIGURATION IMPORTS
# ============================================================================

if __package__:
    from .config import (
        AUTONOMOUS_MODEL_FORMAT_VERSION,
        AUTONOMOUS_MODEL_TARGET_SCHEMA,
        LOGGER,
    )
else:
    from config import (
        AUTONOMOUS_MODEL_FORMAT_VERSION,
        AUTONOMOUS_MODEL_TARGET_SCHEMA,
        LOGGER,
    )


# ============================================================================
# CLIENT IMPORTS
# ============================================================================

if __package__:
    from .client import (
        ClientIdentity,
        ensure_client_directories,
        list_model_files,
    )
else:
    from client import (
        ClientIdentity,
        ensure_client_directories,
        list_model_files,
    )


# ============================================================================
# RUNTIME IMPORTS
# ============================================================================

if __package__:
    from .runtime import RuntimeContext
else:
    from runtime import RuntimeContext


# ============================================================================
# AI ENGINE IMPORTS
# ============================================================================

try:
    if __package__:
        from . import ai
    else:
        import ai

except ImportError:
    ai = None


# ============================================================================
# AI INTEGRATION
# ============================================================================

class AIIntegrationPending(RuntimeError):
    """Raised until ai.py supports full TradingBot identity routing."""


def _identity_kwargs_for_ai(
    function: Any,
    identity: ClientIdentity,
) -> Dict[str, Any]:
    """Build identity arguments only when the AI API supports full isolation."""

    try:
        parameters = inspect.signature(function).parameters

    except (TypeError, ValueError) as error:
        raise AIIntegrationPending(
            "Cannot inspect the AI function signature."
        ) from error

    if "identity" in parameters:
        return {
            "identity": identity,
        }

    required_identity_fields = {
        "user_id",
        "strategy_id",
        "tradingbot_id",
    }

    if required_identity_fields.issubset(parameters):
        return {
            "user_id": identity.user_id,
            "strategy_id": identity.strategy_id,
            "tradingbot_id": identity.tradingbot_id,
        }

    raise AIIntegrationPending(
        "ai.py still accepts only market/user_id and does not yet accept "
        "strategy_id and tradingbot_id. The backend will not load or train "
        "a legacy model because it could belong to another TradingBot."
    )


# ============================================================================
# CHECKPOINT IDENTITY VALIDATION
# ============================================================================

def _verify_checkpoint_identity(
    checkpoint: Dict[str, Any],
    identity: ClientIdentity,
) -> None:
    """Reject checkpoints that do not identify the exact TradingBot owner."""

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "AI checkpoint is not a valid dictionary."
        )

    stored_identity = checkpoint.get("identity")

    if not isinstance(stored_identity, dict):
        stored_identity = checkpoint

    expected = identity.as_dict()

    missing = [
        field_name
        for field_name in (
            "user_id",
            "market",
            "strategy_id",
            "tradingbot_id",
        )
        if stored_identity.get(field_name) != expected[field_name]
    ]

    if missing:
        raise RuntimeError(
            "AI checkpoint identity is missing or does not match "
            "this TradingBot: "
            + ", ".join(missing)
        )


# ============================================================================
# APPROVED MODEL VALIDATION
# ============================================================================

def _verify_approved_model_metadata(
    model_metadata: Dict[str, Any],
    identity: ClientIdentity,
    *,
    expected_model_version_id: Optional[str] = None,
    expected_models_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify one approved autonomous checkpoint against its market registry record."""

    if not isinstance(model_metadata, dict):
        raise RuntimeError(
            "The inference loader returned invalid model metadata."
        )

    _verify_checkpoint_identity(
        model_metadata,
        identity,
    )

    if str(model_metadata.get("market", "")).upper() != identity.market:
        raise RuntimeError(
            "The approved model market does not match this TradingBot."
        )

    if (
        str(model_metadata.get("model_target_schema", "")).upper()
        != AUTONOMOUS_MODEL_TARGET_SCHEMA
    ):
        raise RuntimeError(
            "The approved model does not use the autonomous action/price target schema."
        )

    try:
        format_version = int(
            model_metadata.get("model_format_version", -1)
        )

    except (TypeError, ValueError, OverflowError):
        format_version = -1

    if format_version != AUTONOMOUS_MODEL_FORMAT_VERSION:
        raise RuntimeError(
            "The approved model format is incompatible. Re-train the model."
        )

    model_version_id = str(
        model_metadata.get("model_version_id", "")
    ).strip()

    if not model_version_id:
        raise RuntimeError(
            "The approved .pth does not contain a model_version_id."
        )

    if (
        expected_model_version_id is not None
        and model_version_id != str(expected_model_version_id)
    ):
        raise RuntimeError(
            "The loaded .pth is not the model version selected for activation."
        )

    version_record = model_metadata.get("version_record")

    if not isinstance(version_record, dict):
        raise RuntimeError(
            "The approved .pth has no verified version-registry record."
        )

    registry_status = str(
        model_metadata.get("model_version_status")
        or version_record.get("status")
        or ""
    ).upper()

    if registry_status != "APPROVED":
        raise RuntimeError(
            "Only a registry-approved model can be activated for production inference."
        )

    approval = model_metadata.get("approval")

    if (
        not isinstance(approval, dict)
        or str(approval.get("status", "")).upper() != "APPROVED"
    ):
        raise RuntimeError(
            "The checkpoint does not contain an APPROVED certificate."
        )

    if expected_models_root is not None:
        models_root = (
            Path(expected_models_root)
            .expanduser()
            .resolve()
        )

    else:
        models_root = (
            Path(
                ensure_client_directories(identity).models_root
            )
            .expanduser()
            .resolve()
        )

    raw_model_path = (
        model_metadata.get("model_path")
        or model_metadata.get("loaded_from")
    )

    if not raw_model_path:
        raise RuntimeError(
            "The approved model metadata has no .pth path."
        )

    raw_path = Path(
        str(raw_model_path)
    ).expanduser()

    if raw_path.is_symlink():
        raise RuntimeError(
            "Symbolic-link model paths are not accepted for production inference."
        )

    model_path = raw_path.resolve()

    if (
        model_path.parent != models_root
        or model_path.suffix.lower() != ".pth"
    ):
        raise RuntimeError(
            "The approved model must be a .pth file directly inside "
            "MODELS/<MARKET>."
        )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Approved model file is missing: {model_path}"
        )

    digest = hashlib.sha256()

    with model_path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    actual_file_hash = digest.hexdigest()

    expected_file_hash = str(
        version_record.get("artifact_sha256", "")
    ).lower()

    if (
        len(expected_file_hash) != 64
        or actual_file_hash != expected_file_hash
    ):
        raise RuntimeError(
            "The approved .pth file does not match its "
            "immutable version-registry digest."
        )

    feature_names = model_metadata.get("feature_names")

    if not isinstance(feature_names, (list, tuple)) or not feature_names:
        raise RuntimeError(
            "The approved .pth has no explicit feature order."
        )

    normalized_features = [
        str(item).strip()
        for item in feature_names
    ]

    if (
        any(not item for item in normalized_features)
        or len(set(normalized_features)) != len(normalized_features)
    ):
        raise RuntimeError(
            "The approved .pth feature order is invalid."
        )

    expected_schema_hash = hashlib.sha256(
        "\n".join(normalized_features).encode("utf-8")
    ).hexdigest()

    supplied_schema_hash = str(
        model_metadata.get("feature_schema_hash", "")
    ).lower()

    if supplied_schema_hash != expected_schema_hash:
        raise RuntimeError(
            "The approved .pth feature schema hash does not match its feature order."
        )

    return {
        "model_version_id": model_version_id,
        "model_path": model_path,
        "model_file_sha256": actual_file_hash,
        "feature_names": normalized_features,
        "feature_schema_hash": expected_schema_hash,
        "approval": copy.deepcopy(approval),
        "version_record": copy.deepcopy(version_record),
    }


# ============================================================================
# TESTING MODEL VALIDATION
# ============================================================================

def _verify_testing_model_metadata(
    model_metadata: Dict[str, Any],
    identity: ClientIdentity,
    *,
    expected_model_filename: str,
) -> Dict[str, Any]:
    """Verify an exact market-scoped autonomous model for offline chart testing."""

    if not isinstance(model_metadata, dict):
        raise RuntimeError(
            "The inference loader returned invalid testing model metadata."
        )

    _verify_checkpoint_identity(
        model_metadata,
        identity,
    )

    if str(model_metadata.get("market", "")).upper() != identity.market:
        raise RuntimeError(
            "The selected testing model belongs to another MARKET."
        )

    if (
        str(model_metadata.get("model_target_schema", "")).upper()
        != AUTONOMOUS_MODEL_TARGET_SCHEMA
    ):
        raise RuntimeError(
            "The selected model does not use the autonomous action/price target schema."
        )

    try:
        format_version = int(
            model_metadata.get("model_format_version", -1)
        )

    except (TypeError, ValueError, OverflowError):
        format_version = -1

    if format_version != AUTONOMOUS_MODEL_FORMAT_VERSION:
        raise RuntimeError(
            "The selected model has an incompatible format version."
        )

    filename = str(
        model_metadata.get("model_filename", "")
    ).strip()

    if filename != expected_model_filename:
        raise RuntimeError(
            "The inference loader returned a different model "
            "than the one selected in TESTING."
        )

    paths = ensure_client_directories(identity)

    models_root = (
        Path(paths.models_root)
        .expanduser()
        .resolve()
    )

    raw_model_path = (
        model_metadata.get("loaded_from")
        or model_metadata.get("model_path")
    )

    if not raw_model_path:
        raise RuntimeError(
            "The selected model metadata does not contain its checkpoint path."
        )

    raw_path = Path(
        str(raw_model_path)
    ).expanduser()

    if raw_path.is_symlink():
        raise RuntimeError(
            "Symbolic-link model files are not accepted for historical TESTING."
        )

    model_path = raw_path.resolve()

    if (
        model_path.parent != models_root
        or model_path.name != expected_model_filename
        or model_path.suffix.lower() != ".pth"
    ):
        raise RuntimeError(
            "The selected .pth must be a direct child of MODELS/<MARKET>."
        )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Selected model file does not exist: {model_path}"
        )

    digest = hashlib.sha256()

    with model_path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    actual_hash = digest.hexdigest()

    version_record = model_metadata.get("version_record")

    if isinstance(version_record, dict):
        registered_hash = str(
            version_record.get("artifact_sha256", "")
        ).lower()

        if registered_hash and registered_hash != actual_hash:
            raise RuntimeError(
                "The selected .pth does not match its registered artifact digest."
            )

        registered_identity = version_record.get("identity")

        if (
            isinstance(registered_identity, dict)
            and registered_identity != identity.as_dict()
        ):
            raise RuntimeError(
                "The selected model registry record belongs "
                "to another TradingBot identity."
            )

    feature_names = model_metadata.get("feature_names")

    if not isinstance(feature_names, (list, tuple)) or not feature_names:
        raise RuntimeError(
            "The selected model has no feature-name contract."
        )

    normalized_features = [
        str(value).strip()
        for value in feature_names
    ]

    if (
        any(not value for value in normalized_features)
        or len(set(normalized_features)) != len(normalized_features)
    ):
        raise RuntimeError(
            "The selected model feature order is invalid."
        )

    feature_hash = hashlib.sha256(
        "\n".join(normalized_features).encode("utf-8")
    ).hexdigest()

    if (
        str(model_metadata.get("feature_schema_hash", "")).lower()
        != feature_hash
    ):
        raise RuntimeError(
            "The selected model feature schema hash is invalid."
        )

    return {
        "model_version_id": str(
            model_metadata.get("model_version_id") or ""
        ),
        "model_path": model_path,
        "model_file_sha256": actual_hash,
        "feature_names": normalized_features,
        "feature_schema_hash": feature_hash,
    }


# ============================================================================
# APPROVED MODEL LOADING
# ============================================================================

def _load_approved_model_without_runtime(
    runtime: RuntimeContext,
    expected_model_version_id: str,
    models_root: Path,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Reload the exact approved .pth while its RUNTIME directory is absent."""

    if ai is None or not callable(getattr(ai, "load_model", None)):
        raise AIIntegrationPending(
            "ai.py does not expose load_model()."
        )

    identity_kwargs = _identity_kwargs_for_ai(
        ai.load_model,
        runtime.identity,
    )

    try:
        parameters = inspect.signature(
            ai.load_model
        ).parameters

    except (TypeError, ValueError) as error:
        raise AIIntegrationPending(
            "Cannot inspect ai.load_model() signature."
        ) from error

    if "model_version_id" not in parameters:
        raise AIIntegrationPending(
            "ai.load_model() must support explicit model_version_id selection."
        )

    identity_kwargs["model_version_id"] = str(
        expected_model_version_id
    )

    model, scaler, metadata = ai.load_model(
        runtime.market,
        **identity_kwargs,
    )

    if model is None or scaler is None:
        raise RuntimeError(
            "The approved .pth did not restore both model and embedded scaler."
        )

    _verify_approved_model_metadata(
        metadata,
        runtime.identity,
        expected_model_version_id=expected_model_version_id,
        expected_models_root=models_root,
    )

    return model, scaler, metadata


# ============================================================================
# STRATEGY CACHE INVALIDATION
# ============================================================================

def _invalidate_runtime_strategy_cache(
    runtime: RuntimeContext,
) -> None:
    """Invalidate the strategy cache after a model or input change."""

    if __package__:
        from .snapshots import _invalidate_strategy_cache
    else:
        from snapshots import _invalidate_strategy_cache

    _invalidate_strategy_cache(runtime)


# ============================================================================
# AI RUNTIME LOADING
# ============================================================================

def load_ai_runtime(
    runtime: RuntimeContext,
    model_version_id: Optional[str] = None,
) -> bool:
    """Load a verified approved model without discarding a working prior model."""

    if ai is None:
        runtime.ai_error = (
            "The ai.py module could not be imported."
        )

        if runtime.ai_model is None:
            runtime.clear_ai_artifacts(runtime.ai_error)

        return False

    previous_model = runtime.ai_model
    session = runtime.current_session

    try:
        identity_kwargs = _identity_kwargs_for_ai(
            ai.load_model,
            runtime.identity,
        )

        if model_version_id is not None:
            try:
                load_parameters = inspect.signature(
                    ai.load_model
                ).parameters

            except (TypeError, ValueError) as error:
                raise AIIntegrationPending(
                    "Cannot inspect ai.load_model() signature."
                ) from error

            if "model_version_id" not in load_parameters:
                raise AIIntegrationPending(
                    "ai.load_model() must support explicit model_version_id selection."
                )

            identity_kwargs["model_version_id"] = str(
                model_version_id
            )

        model, scaler, model_metadata = ai.load_model(
            runtime.market,
            **identity_kwargs,
        )

        verified_model = _verify_approved_model_metadata(
            model_metadata,
            runtime.identity,
            expected_model_version_id=model_version_id,
        )

        if (
            str(model_metadata.get("model_target_schema", "")).upper()
            != AUTONOMOUS_MODEL_TARGET_SCHEMA
        ):
            raise RuntimeError(
                "The approved model does not use the autonomous action/price target schema."
            )

        market_candles = ai.load_all_market_candles(
            runtime.market,
            identity=runtime.identity,
        )

        if (
            not isinstance(market_candles, dict)
            or not any(market_candles.values())
        ):
            timeframe_list = list(
                getattr(
                    ai,
                    "SUPPORTED_TIMEFRAMES",
                    (runtime.active_timeframe,),
                )
            )

            market_candles = ai.load_candles_for_timeframes(
                runtime.market,
                timeframe_list,
                identity=runtime.identity,
            )

        if (
            not isinstance(market_candles, dict)
            or not any(market_candles.values())
        ):
            raise RuntimeError(
                f"No closed market candle history is available "
                f"for {runtime.market}."
            )

        runtime.set_ai_artifacts(
            model,
            scaler,
            model_metadata,
            market_candles,
            model_version=model_metadata.get("model_version_id"),
            scaler_version=model_metadata.get("scaler_version_id"),
            dataset_version=model_metadata.get("dataset_version_id"),
        )

        model_info = {
            **runtime.identity.as_dict(),
            "model_status": (
                model_metadata.get("model_version_status")
                or (model_metadata.get("version_record") or {}).get("status")
            ),
            "model_version_id": model_metadata.get("model_version_id"),
            "dataset_version_id": model_metadata.get("dataset_version_id"),
            "scaler_version_id": model_metadata.get("scaler_version_id"),
            "model_target_schema": model_metadata.get("model_target_schema"),
            "feature_count": len(
                model_metadata.get("feature_names", ())
            ),
            "feature_schema_hash": model_metadata.get("feature_schema_hash"),
            "trained_at": model_metadata.get("trained_at"),
            "approval": copy.deepcopy(
                model_metadata.get("approval", {})
            ),
            "calibration_status": model_metadata.get(
                "calibration_status",
                "NOT_CALIBRATED",
            ),
            "model_path": str(verified_model["model_path"]),
            "model_file_sha256": verified_model["model_file_sha256"],
            "feature_names": list(verified_model["feature_names"]),
            "feature_schema_hash": verified_model["feature_schema_hash"],
        }

        for timeframe_session in runtime.timeframe_sessions.values():
            timeframe_session.model_available = True
            timeframe_session.model_info = copy.deepcopy(model_info)

        runtime.ai_error = None

        _invalidate_runtime_strategy_cache(runtime)

        return True

    except FileNotFoundError as error:
        runtime.ai_error = str(error)

        if previous_model is None:
            runtime.clear_ai_artifacts(str(error))

        else:
            LOGGER.warning(
                "Could not replace the active approved model for %s; "
                "keeping version %s: %s",
                runtime.identity.key,
                runtime.ai_model_version,
                error,
            )

        return False

    except Exception as error:
        runtime.ai_error = str(error)

        if previous_model is None:
            runtime.clear_ai_artifacts(str(error))

        else:
            LOGGER.warning(
                "Could not replace the active approved model for %s; "
                "keeping version %s: %s",
                runtime.identity.key,
                runtime.ai_model_version,
                error,
            )

        return False


# ============================================================================
# AI TRAINING INTEGRATION
# ============================================================================

def _train_ai_for_runtime(
    runtime: RuntimeContext,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Call ai.py with identity and optional training progress reporting."""

    if ai is None:
        raise AIIntegrationPending(
            "The ai.py module could not be imported."
        )

    identity_kwargs = _identity_kwargs_for_ai(
        ai.train_market,
        runtime.identity,
    )

    if progress_callback is not None:
        try:
            parameters = inspect.signature(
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
# AI DATA PREPARATION
# ============================================================================

def _prepare_ai_data_for_runtime(
    runtime: RuntimeContext,
) -> Dict[str, Any]:
    """Prepare and store training data for one exact TradingBot identity."""

    if ai is None:
        raise AIIntegrationPending(
            "The ai.py module could not be imported."
        )

    prepare_function = getattr(
        ai,
        "prepare_and_store_training_data",
        None,
    )

    if not callable(prepare_function):
        raise AIIntegrationPending(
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
# MODEL FILE RESOLUTION
# ============================================================================

def _load_testing_models(
    runtime: RuntimeContext,
) -> list[str]:
    """Return the natural-sorted model filenames available for this MARKET."""

    try:
        return [
            path.name
            for path in list_model_files(runtime.identity)
        ]

    except Exception as error:
        LOGGER.warning(
            "Could not list models for %s: %s",
            runtime.key,
            error,
        )

        return []


def _safe_model_filename(
    runtime: RuntimeContext,
    value: Any,
) -> str:
    """Resolve a user-supplied filename against the current MARKET model list."""

    raw = str(value or "").strip()

    if (
        not raw
        or Path(raw).name != raw
        or "/" in raw
        or "\\" in raw
    ):
        raise ValueError(
            "Select a valid .pth model filename, not a filesystem path."
        )

    if Path(raw).suffix.lower() != ".pth":
        raise ValueError(
            "The selected model must have a .pth extension."
        )

    available = _load_testing_models(runtime)

    match = next(
        (
            name
            for name in available
            if name == raw
        ),
        None,
    )

    if match is None:
        raise ValueError(
            f"Model {raw!r} is not available in MODELS/{runtime.market}/."
        )

    return match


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
# MODEL APPROVAL
# ============================================================================

def approve_model_for_runtime(
    runtime: RuntimeContext,
    model_version_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Approve one tested DRAFT and activate that exact signed .pth file."""

    if (
        ai is None
        or not callable(getattr(ai, "approve_evaluated_model", None))
    ):
        raise AIIntegrationPending(
            "ai.py does not expose approve_evaluated_model()."
        )

    session = runtime.current_session

    selected_version = _resolve_model_version_for_runtime(
        runtime,
        model_version_id,
    )

    evaluation_report = session.__dict__.get(
        "_spectline_last_evaluation_report"
    )

    testing_report = session.__dict__.get(
        "_spectline_last_testing_report"
    )

    if not isinstance(evaluation_report, dict):
        raise RuntimeError(
            "Run held-out model evaluation before approval."
        )

    if not isinstance(testing_report, dict):
        raise RuntimeError(
            "Run historical model testing before approval."
        )

    if (
        str(evaluation_report.get("model_version_id", ""))
        != selected_version
    ):
        raise RuntimeError(
            "The saved evaluation belongs to a different model version."
        )

    if (
        str(testing_report.get("model_version_id", ""))
        != selected_version
    ):
        raise RuntimeError(
            "The saved historical test belongs to a different model version."
        )

    if evaluation_report.get("identity") != runtime.identity.as_dict():
        raise RuntimeError(
            "The evaluation report belongs to a different TradingBot identity."
        )

    if testing_report.get("identity") != runtime.identity.as_dict():
        raise RuntimeError(
            "The historical test report belongs to a different TradingBot identity."
        )

    if (
        str(testing_report.get("model_target_schema", "")).upper()
        != AUTONOMOUS_MODEL_TARGET_SCHEMA
    ):
        raise RuntimeError(
            "The historical test report does not use "
            "the autonomous action/price target schema."
        )

    if testing_report.get("split") != "test":
        raise RuntimeError(
            "Historical model testing must use the independent test split."
        )

    if (
        testing_report.get("testing_mode")
        != "FROZEN_MODEL_CHRONOLOGICAL_FORWARD_TEST"
    ):
        raise RuntimeError(
            "The saved report is not a frozen chronological model test."
        )

    evaluation_artifact = evaluation_report.get(
        "evaluation_artifact",
        {},
    )

    if (
        not isinstance(evaluation_artifact, dict)
        or evaluation_artifact.get("storage") != "RUNTIME"
        or evaluation_artifact.get("verified") is not True
    ):
        raise RuntimeError(
            "A verified RUNTIME evaluation report is required for approval."
        )

    evaluation_gate = evaluation_report.get(
        "approval_gate",
        {},
    )

    if (
        not isinstance(evaluation_gate, dict)
        or evaluation_gate.get("evaluated_split") != "test"
        or evaluation_gate.get("passed") is not True
        or evaluation_gate.get("approval_eligible") is not True
    ):
        raise RuntimeError(
            "The independent held-out evaluation gate did not pass."
        )

    testing_integrity = testing_report.get(
        "integrity",
        {},
    )

    if (
        not isinstance(testing_integrity, dict)
        or any(
            testing_integrity.get(flag) is not True
            for flag in (
                "chronological_purge_verified",
                "test_rows_excluded_from_scaler_fit",
                "test_rows_excluded_from_model_training",
                "model_weights_frozen_during_test",
            )
        )
    ):
        raise RuntimeError(
            "The historical test integrity checks are incomplete."
        )

    version_integrity = testing_report.get(
        "version_integrity",
        {},
    )

    if (
        not isinstance(version_integrity, dict)
        or any(
            not isinstance(version_integrity.get(name), dict)
            or version_integrity[name].get("valid") is not True
            for name in (
                "model",
                "dataset",
                "scaler",
            )
        )
    ):
        raise RuntimeError(
            "The historical test did not verify every required test dependency."
        )

    evaluation_model_hash = str(
        evaluation_report.get("model_artifact_sha256", "")
    ).lower()

    testing_model_hash = str(
        testing_report.get("model_artifact_sha256", "")
    ).lower()

    if (
        not evaluation_model_hash
        or evaluation_model_hash != testing_model_hash
    ):
        raise RuntimeError(
            "Evaluation and historical testing did not use "
            "the same immutable .pth file."
        )

    testing_run_id = str(
        testing_report.get("testing_run_id") or ""
    ).strip()

    report_loader = getattr(
        ai,
        "load_test_report",
        None,
    )

    if not testing_run_id or not callable(report_loader):
        raise RuntimeError(
            "A persisted, verifiable historical test report "
            "is required for approval."
        )

    verified_testing_report = report_loader(
        testing_run_id,
        identity=runtime.identity,
        verify=True,
    )

    verification = verified_testing_report.get(
        "report_verification",
        {},
    )

    if (
        not isinstance(verification, dict)
        or verification.get("valid") is not True
    ):
        raise RuntimeError(
            "The persisted historical test report failed its integrity check."
        )

    if (
        str(verified_testing_report.get("model_version_id", ""))
        != selected_version
    ):
        raise RuntimeError(
            "The persisted historical test report references "
            "another model version."
        )

    if (
        verified_testing_report.get("identity")
        != runtime.identity.as_dict()
    ):
        raise RuntimeError(
            "The persisted historical test report identity "
            "does not match this TradingBot."
        )

    approval_result = ai.approve_evaluated_model(
        selected_version,
        evaluation_report,
        identity=runtime.identity,
    )

    # Pin activation to the exact candidate just approved,
    # not merely the latest approved model for this customer and market.

    if not load_ai_runtime(
        runtime,
        model_version_id=selected_version,
    ):
        raise RuntimeError(
            "The model was approved but could not be loaded "
            "for production inference: "
            + str(runtime.ai_error or "unknown model loading error")
        )

    if str(runtime.ai_model_version or "") != selected_version:
        raise RuntimeError(
            "A different model version was activated after approval."
        )

    loaded_metadata = runtime.ai_checkpoint

    verified_model = _verify_approved_model_metadata(
        loaded_metadata,
        runtime.identity,
        expected_model_version_id=selected_version,
    )

    return {
        "model_version_id": selected_version,
        "approval": copy.deepcopy(
            loaded_metadata.get("approval", {})
        ),
        "approval_operation": (
            approval_result.to_dict()
            if callable(
                getattr(approval_result, "to_dict", None)
            )
            else approval_result
        ),
        "active_model_version": runtime.ai_model_version,
        "model_status": str(
            loaded_metadata.get("model_version_status")
            or (
                loaded_metadata.get("version_record")
                or {}
            ).get("status", "")
        ).upper(),
        "runtime_status": runtime.ai_status,
        "model_path": str(verified_model["model_path"]),
        "model_file_sha256": verified_model["model_file_sha256"],
        "runtime_load_verified": True,
    }
