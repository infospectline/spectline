"""Identity-isolated Learning setup storage and timeline adapters for Spectline."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import copy
import hashlib
import json
import math
import re
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from .client import (
        ClientIdentity,
        get_ai_setup_path,
        get_learning_setups_path,
        resolve_identity,
    )
except ImportError:
    from client import (
        ClientIdentity,
        get_ai_setup_path,
        get_learning_setups_path,
        resolve_identity,
    )


# ============================================================================
# CONFIGURATION
# ============================================================================

SETUP_SCHEMA_VERSION = 2
AI_SETUP_SCHEMA_VERSION = 3
AI_SETUP_OUTCOMES = frozenset({"TP", "SL", "PROTECTED_SL", "BE", "AMBIGUOUS", "OPEN", "WIN", "LOSS", "BREAKEVEN"})
_AI_MODEL_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,123}\.pth$", re.IGNORECASE)
VALID_RR_MODES = frozenset({"OFF", "2x", "3x"})
PROBABILITY_FIELD = "predicted_probability_at_entry"
OUTCOME_FIELD = "actual_outcome"


# ============================================================================
# ERRORS
# ============================================================================

class SetupStorageError(RuntimeError):
    """Raised when Learning setup data cannot be safely read or written."""


class SetupValidationError(SetupStorageError, ValueError):
    """Raised when a Learning setup contains invalid identity or trade data."""


# ============================================================================
# FILE LOCKS
# ============================================================================

_LOCKS: Dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _get_file_lock(path: Path) -> threading.RLock:
    """Return a process-local reentrant lock for one setup archive."""
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
    return lock


# ============================================================================
# IDENTITY AND PATH RESOLUTION
# ============================================================================

IdentityInput = Union[ClientIdentity, str]


def _resolve_setup_identity(
    market_or_identity: IdentityInput,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> ClientIdentity:
    """Resolve the exact customer, market, strategy and TradingBot identity."""
    identity_fields = (user_id, strategy_id, tradingbot_id)

    if isinstance(market_or_identity, ClientIdentity):
        if any(value is not None for value in identity_fields):
            raise TypeError(
                "Do not pass separate identity fields together with ClientIdentity."
            )
        return market_or_identity

    if not isinstance(market_or_identity, str) or not market_or_identity.strip():
        raise TypeError(
            "market_or_identity must be a non-empty market string or ClientIdentity."
        )

    return resolve_identity(
        market=market_or_identity,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )


def identity_to_dict(identity: ClientIdentity) -> Dict[str, str]:
    """Return the four identity fields used to isolate customer Learning data."""
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")

    values = {
        "user_id": getattr(identity, "user_id", None),
        "market": getattr(identity, "market", None),
        "strategy_id": getattr(identity, "strategy_id", None),
        "tradingbot_id": getattr(identity, "tradingbot_id", None),
    }
    missing = [key for key, value in values.items() if value is None or not str(value).strip()]
    if missing:
        raise SetupValidationError(
            "TradingBot identity is incomplete: " + ", ".join(missing)
        )
    return {key: str(value) for key, value in values.items()}


def setup_file_path(
    identity: ClientIdentity,
    create_parent: bool = False,
) -> Path:
    """Return the MANUAL SETUP JSON path for one exact TradingBot identity."""
    identity_to_dict(identity)
    path = Path(get_learning_setups_path(identity)).expanduser().resolve()

    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)

    return path


def _validate_ai_model_filename(identity: ClientIdentity, model_filename: str) -> str:
    """Validate that one model filename belongs to the identity market."""
    identity_to_dict(identity)
    if not isinstance(model_filename, str) or not model_filename.strip():
        raise SetupValidationError("model_filename must be a non-empty .pth filename.")

    filename = model_filename.strip()
    if Path(filename).name != filename or not _AI_MODEL_FILENAME_RE.fullmatch(filename):
        raise SetupValidationError("model_filename must be a safe .pth filename without a directory path.")

    model_stem = Path(filename).stem.casefold()
    market_stem = str(identity.market).casefold()
    if not (
        model_stem == market_stem
        or model_stem.startswith(market_stem + "_")
        or model_stem.startswith(market_stem + "-")
        or model_stem.startswith(market_stem + ".")
    ):
        raise SetupValidationError(
            f"Model filename {filename!r} does not belong to market {identity.market!r}."
        )
    return filename


def _legacy_ai_setup_file_path(
    identity: ClientIdentity,
    model_filename: str,
) -> Path:
    """Return the pre-market-folder AI SETUP path for safe migration."""
    filename = _validate_ai_model_filename(identity, model_filename)
    try:
        path = Path(get_ai_setup_path(identity, filename)).expanduser().resolve()
    except (TypeError, ValueError) as error:
        raise SetupValidationError(f"Invalid AI model filename: {error}") from error
    if path.suffix.lower() != ".json":
        raise SetupValidationError("AI setup storage must use a .json file.")
    return path


def ai_setup_file_path(
    identity: ClientIdentity,
    model_filename: str,
    create_parent: bool = False,
) -> Path:
    """Return the AI SETUP JSON path isolated by MARKET and exact model filename."""
    filename = _validate_ai_model_filename(identity, model_filename)
    legacy_path = _legacy_ai_setup_file_path(identity, filename)
    market_directory = legacy_path.parent / str(identity.market).upper()
    path = (market_directory / f"{Path(filename).stem.casefold()}.json").resolve()

    if path.parent != market_directory.resolve():
        raise SetupValidationError("AI setup path escaped its market directory.")
    if path.suffix.lower() != ".json":
        raise SetupValidationError("AI setup storage must use a .json file.")

    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)

    return path


def _trading_setup_path(
    symbol: str,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> str:
    """Return the legacy-compatible path for one resolved TradingBot."""
    identity = _resolve_setup_identity(
        symbol,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    return str(setup_file_path(identity, create_parent=True))


# ============================================================================
# JSON VALIDATION AND STORAGE
# ============================================================================

def _validate_setup_list(setups: Any) -> List[Dict[str, Any]]:
    """Validate and normalize the complete market setup archive."""
    if not isinstance(setups, list):
        raise SetupValidationError("Learning setup archive must contain a JSON list.")

    copied: List[Dict[str, Any]] = []

    obsolete_fields = (
        "setup_id",
        "trade_id",
        "trade_record_id",
        "runtime_trade_id",
        "exit_time",
        "outcome_known_at",
        "outcome_source",
    )

    for index, item in enumerate(setups, start=1):
        if not isinstance(item, dict):
            raise SetupValidationError(
                f"Learning setup at index {index} must be a JSON object."
            )

        record = copy.deepcopy(item)

        for field_name in obsolete_fields:
            record.pop(field_name, None)

        record["id"] = index

        raw_outcome = record.get(OUTCOME_FIELD)

        if raw_outcome is None or str(raw_outcome).strip() == "":
            record[OUTCOME_FIELD] = None
        elif isinstance(raw_outcome, bool):
            raise SetupValidationError(
                f"Invalid actual_outcome in setup {index}."
            )
        else:
            outcome = str(raw_outcome).strip().upper()

            if outcome in {"1", "1.0"}:
                outcome = "TP"
            elif outcome in {"0", "0.0"}:
                outcome = "SL"

            if outcome not in {"TP", "SL", "AMBIGUOUS"}:
                raise SetupValidationError(
                    f"Invalid actual_outcome in setup {index}: {raw_outcome}"
                )

            record[OUTCOME_FIELD] = outcome

        copied.append(record)

    try:
        json.dumps(copied, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise SetupValidationError(
            f"Learning setup data is not valid JSON: {error}"
        ) from error

    return copied


def _read_setup_file(path: Path) -> List[Dict[str, Any]]:
    """Read one setup archive without hiding malformed or corrupted data."""
    if not path.is_file():
        return []

    try:
        with path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)
    except json.JSONDecodeError as error:
        raise SetupStorageError(
            f"Learning setup JSON is malformed at line {error.lineno}, "
            f"column {error.colno}: {path}"
        ) from error
    except OSError as error:
        raise SetupStorageError(
            f"Could not read Learning setups from {path}: {error}"
        ) from error

    return _validate_setup_list(data)


def _write_setup_file(
    path: Path,
    setups: List[Dict[str, Any]],
) -> None:
    """Atomically replace one JSON archive after validating all records."""
    normalized_setups = _validate_setup_list(setups)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None

    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(path.parent),
        )
        temporary_path = Path(temporary_name)

        with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
            json.dump(
                normalized_setups,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)
        temporary_path = None

        try:
            directory_fd = os.open(str(path.parent), getattr(os, "O_DIRECTORY", 0) | os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except (AttributeError, OSError):
            pass

    except (OSError, TypeError, ValueError) as error:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise SetupStorageError(
            f"Could not save Learning setups to {path}: {error}"
        ) from error


def _load_setup_archive(path: Path) -> List[Dict[str, Any]]:
    """Load one independently locked setup archive."""
    with _get_file_lock(path):
        return copy.deepcopy(_read_setup_file(path))


def _replace_setup_archive(path: Path, setups: List[Dict[str, Any]]) -> None:
    """Replace one setup archive atomically."""
    normalized_setups = _validate_setup_list(setups)
    path.parent.mkdir(parents=True, exist_ok=True)

    with _get_file_lock(path):
        _write_setup_file(path, normalized_setups)


def _save_setup_record(path: Path, setup: Dict[str, Any]) -> Dict[str, Any]:
    """Create or update one record in the selected setup archive."""
    if not isinstance(setup, dict):
        raise TypeError("setup must be a dictionary.")

    path.parent.mkdir(parents=True, exist_ok=True)
    incoming = copy.deepcopy(setup)

    obsolete_fields = (
        "setup_id",
        "trade_id",
        "trade_record_id",
        "runtime_trade_id",
        "exit_time",
        "outcome_known_at",
        "outcome_source",
    )

    for field_name in obsolete_fields:
        incoming.pop(field_name, None)

    requested_id = _parse_setup_id(incoming.get("id"))

    with _get_file_lock(path):
        setups = _read_setup_file(path)
        existing_index = (
            _find_setup_index(setups, requested_id)
            if requested_id is not None
            else None
        )

        if existing_index is None:
            incoming["id"] = _next_trading_setup_id(setups)
            merged = incoming
            setups.append(merged)
        else:
            incoming["id"] = requested_id
            merged = copy.deepcopy(setups[existing_index])
            merged.update(incoming)
            merged["id"] = requested_id
            setups[existing_index] = merged

        rr_mode = merged.get("rr_mode", "OFF")
        if rr_mode not in VALID_RR_MODES:
            merged["rr_mode"] = "OFF"

        _write_setup_file(path, setups)

    return copy.deepcopy(merged)


def _delete_setup_record(path: Path, setup_id: int) -> bool:
    """Delete one record from the selected setup archive."""
    parsed_setup_id = _parse_setup_id(setup_id)
    if parsed_setup_id is None:
        return False

    with _get_file_lock(path):
        setups = _read_setup_file(path)
        existing_index = _find_setup_index(setups, parsed_setup_id)
        if existing_index is None:
            return False
        del setups[existing_index]
        _write_setup_file(path, setups)

    return True


def _load_trading_setups(
    symbol: IdentityInput,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load MANUAL SETUP records for one customer, market, strategy and bot."""
    identity = _resolve_setup_identity(
        symbol,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    return _load_setup_archive(setup_file_path(identity))


def _save_trading_setups(
    symbol: IdentityInput,
    setups: List[Dict[str, Any]],
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> None:
    """Replace the complete MANUAL SETUP archive for one TradingBot."""
    identity = _resolve_setup_identity(
        symbol,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    _replace_setup_archive(setup_file_path(identity), setups)


# ============================================================================
# SETUP ID MANAGEMENT
# ============================================================================

def _parse_setup_id(value: Any) -> Optional[int]:
    """Convert a positive integer setup ID without accepting booleans or fractions."""
    if isinstance(value, bool) or value is None:
        return None

    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None

    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        numeric = float(parsed)

    if not math.isfinite(numeric) or numeric != float(parsed) or parsed <= 0:
        return None
    return parsed


def _next_trading_setup_id(setups: List[Dict[str, Any]]) -> int:
    """Return the next positive numeric setup ID for one TradingBot."""
    identifiers = [
        parsed
        for item in setups
        if isinstance(item, dict)
        for parsed in [_parse_setup_id(item.get("id"))]
        if parsed is not None
    ]
    return max(identifiers, default=0) + 1


def _find_setup_index(setups: List[Dict[str, Any]], setup_id: int) -> Optional[int]:
    """Find the archive index of a setup with the requested numeric ID."""
    for index, item in enumerate(setups):
        if _parse_setup_id(item.get("id")) == setup_id:
            return index
    return None


# ============================================================================
# LEARNING SETUP OPERATIONS
# ============================================================================

def load_learning_setups(identity: ClientIdentity) -> List[Dict[str, Any]]:
    """Load MANUAL SETUP trades for one exact TradingBot identity."""
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    return _load_setup_archive(setup_file_path(identity))


def get_trading_setups(
    symbol: IdentityInput,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return saved MANUAL SETUP records using the legacy backend call signature."""
    return _load_trading_setups(
        symbol,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )


def save_learning_setup(
    identity: ClientIdentity,
    setup: Dict[str, Any],
) -> Dict[str, Any]:
    """Create or update one MANUAL SETUP trade."""
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    return save_trading_setup(identity, setup)


def save_trading_setup(
    symbol: IdentityInput,
    setup: Dict[str, Any],
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update one MANUAL SETUP trade without losing partial-update fields."""
    identity = _resolve_setup_identity(
        symbol,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    return _save_setup_record(setup_file_path(identity), setup)


def delete_learning_setup(identity: ClientIdentity, setup_id: int) -> bool:
    """Delete one MANUAL SETUP trade without affecting other archives."""
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    return delete_trading_setup(identity, setup_id)


def delete_trading_setup(
    symbol: IdentityInput,
    setup_id: int,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> bool:
    """Delete one MANUAL SETUP trade for the resolved identity."""
    identity = _resolve_setup_identity(
        symbol,
        user_id=user_id,
        strategy_id=strategy_id,
        tradingbot_id=tradingbot_id,
    )
    return _delete_setup_record(setup_file_path(identity), setup_id)


# ============================================================================
# AI SETUP OPERATIONS
# ============================================================================

def _normalize_ai_run_id(value: Any) -> Optional[str]:
    """Validate an optional historical testing run identifier."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise SetupValidationError("run_id must be a non-empty string when supplied.")
    run_id = str(value).strip()
    if not run_id or len(run_id) > 160 or any(ord(char) < 32 for char in run_id):
        raise SetupValidationError("run_id must contain 1 to 160 printable characters.")
    return run_id


def _normalize_ai_action(record: Dict[str, Any]) -> Optional[str]:
    """Return a normalized BUY/SELL action where one is available."""
    value = record.get("action", record.get("direction"))
    if value is None:
        return None
    action = str(value).strip().upper()
    if action in {"LONG", "BUY", "BULL", "BULLISH"}:
        return "BUY"
    if action in {"SHORT", "SELL", "BEAR", "BEARISH"}:
        return "SELL"
    if action in {"WAIT", "NONE", "NO_TRADE"}:
        return "WAIT"
    return action or None


def _ai_trade_key(
    record: Dict[str, Any],
    market: str,
    model_filename: str,
) -> Optional[str]:
    """Build a stable key so replaying the same model does not duplicate trades."""
    timestamp_value = None
    for field_name in (
        "decision_time",
        "predicted_at",
        "prediction_time",
        "entry_time",
        "opened_at",
        "time",
    ):
        timestamp_value = _manual_parse_timestamp(record.get(field_name))
        if timestamp_value is not None:
            break

    action = _normalize_ai_action(record)
    if timestamp_value is None or action not in {"BUY", "SELL"}:
        return None

    def stable_number(*values: Any) -> Optional[str]:
        for value in values:
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(number):
                return format(number, ".12g")
        return None

    payload = {
        "market": str(market).upper(),
        "model_filename": str(model_filename).casefold(),
        "decision_time": int(timestamp_value),
        "action": action,
        "entry": stable_number(record.get("entry"), record.get("entry_price")),
        "sl": stable_number(record.get("initial_sl"), record.get("sl")),
        "tp": stable_number(record.get("tp"), record.get("take_profit")),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_ai_setup_list(
    setups: Any,
    *,
    market: str,
    model_filename: str,
) -> List[Dict[str, Any]]:
    """Validate an AI archive while preserving stable trade IDs and AI outcomes."""
    if not isinstance(setups, list):
        raise SetupValidationError("AI setup archive must contain a JSON list.")

    normalized: List[Dict[str, Any]] = []
    used_ids = set()
    next_id = 1
    expected_market = str(market).upper()
    expected_model = str(model_filename)

    for index, item in enumerate(setups, start=1):
        if not isinstance(item, dict):
            raise SetupValidationError(f"AI setup at index {index} must be a JSON object.")
        record = copy.deepcopy(item)

        record_market = record.get("market", record.get("model_symbol"))
        if record_market is not None and str(record_market).strip().upper() != expected_market:
            raise SetupValidationError(
                f"AI setup at index {index} belongs to another market: {record_market!r}."
            )
        record_model = record.get("model_filename")
        if record_model is not None and str(record_model).strip().casefold() != expected_model.casefold():
            raise SetupValidationError(
                f"AI setup at index {index} belongs to another model: {record_model!r}."
            )

        requested_id = _parse_setup_id(record.get("id"))
        if requested_id is None:
            while next_id in used_ids:
                next_id += 1
            requested_id = next_id
        if requested_id in used_ids:
            raise SetupValidationError(f"Duplicate AI setup ID: {requested_id}.")
        used_ids.add(requested_id)
        next_id = max(next_id, requested_id + 1)
        record["id"] = requested_id

        raw_outcome = record.get(OUTCOME_FIELD)
        if raw_outcome is None or str(raw_outcome).strip() == "":
            record[OUTCOME_FIELD] = None
        elif isinstance(raw_outcome, bool):
            raise SetupValidationError(f"Invalid actual_outcome in AI setup {requested_id}.")
        else:
            outcome = str(raw_outcome).strip().upper()
            if outcome in {"1", "1.0"}:
                outcome = "TP"
            elif outcome in {"0", "0.0"}:
                outcome = "SL"
            if outcome not in AI_SETUP_OUTCOMES:
                raise SetupValidationError(
                    f"Invalid actual_outcome in AI setup {requested_id}: {raw_outcome!r}."
                )
            record[OUTCOME_FIELD] = outcome

        record["source"] = "AI"
        record["trade_source"] = "ai"
        record["market"] = expected_market
        record["model_filename"] = expected_model
        record["ai_setup_schema_version"] = AI_SETUP_SCHEMA_VERSION

        run_id = _normalize_ai_run_id(record.get("run_id"))
        if run_id is not None:
            record["run_id"] = run_id
        elif "run_id" in record:
            record.pop("run_id", None)

        raw_run_ids = record.get("run_ids", [])
        if raw_run_ids is None:
            raw_run_ids = []
        if not isinstance(raw_run_ids, list):
            raise SetupValidationError(f"run_ids in AI setup {requested_id} must be a list.")
        run_ids: List[str] = []
        for raw_run_id in raw_run_ids:
            normalized_run_id = _normalize_ai_run_id(raw_run_id)
            if normalized_run_id is not None and normalized_run_id not in run_ids:
                run_ids.append(normalized_run_id)
        if run_id is not None and run_id not in run_ids:
            run_ids.append(run_id)
        if run_ids:
            record["run_ids"] = run_ids
        else:
            record.pop("run_ids", None)

        trade_key = record.get("trade_key")
        if trade_key is not None:
            trade_key = str(trade_key).strip()
            if not trade_key or len(trade_key) > 128:
                raise SetupValidationError(f"Invalid trade_key in AI setup {requested_id}.")
            record["trade_key"] = trade_key

        normalized.append(record)

    try:
        json.dumps(normalized, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise SetupValidationError(f"AI setup data is not valid JSON: {error}") from error

    return normalized


def _read_ai_setup_file(
    path: Path,
    *,
    identity: ClientIdentity,
    model_filename: str,
) -> List[Dict[str, Any]]:
    """Read and validate one model-specific AI archive."""
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)
    except json.JSONDecodeError as error:
        raise SetupStorageError(
            f"AI setup JSON is malformed at line {error.lineno}, column {error.colno}: {path}"
        ) from error
    except OSError as error:
        raise SetupStorageError(f"Could not read AI setups from {path}: {error}") from error

    return _validate_ai_setup_list(
        data,
        market=identity.market,
        model_filename=model_filename,
    )


def _write_ai_setup_file(
    path: Path,
    setups: List[Dict[str, Any]],
    *,
    identity: ClientIdentity,
    model_filename: str,
) -> None:
    """Atomically write an AI archive without renumbering existing trade IDs."""
    normalized = _validate_ai_setup_list(
        setups,
        market=identity.market,
        model_filename=model_filename,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None
    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(path.parent),
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
            json.dump(normalized, file, indent=4, ensure_ascii=False, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
        try:
            directory_fd = os.open(
                str(path.parent),
                getattr(os, "O_DIRECTORY", 0) | os.O_RDONLY,
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except (AttributeError, OSError):
            pass
    except (OSError, TypeError, ValueError) as error:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise SetupStorageError(f"Could not save AI setups to {path}: {error}") from error


def _migrate_legacy_ai_setup_archive(
    path: Path,
    legacy_path: Path,
    *,
    identity: ClientIdentity,
    model_filename: str,
) -> bool:
    """Copy a legacy flat AI archive into its MARKET folder without deleting it."""
    if path.resolve() == legacy_path.resolve() or not legacy_path.is_file():
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    with _get_file_lock(path):
        if path.exists():
            return False
        legacy_records = _read_ai_setup_file(
            legacy_path,
            identity=identity,
            model_filename=model_filename,
        )
        if not legacy_records:
            return False
        _write_ai_setup_file(
            path,
            legacy_records,
            identity=identity,
            model_filename=model_filename,
        )
        return True


def _prepare_ai_record(
    identity: ClientIdentity,
    model_filename: str,
    setup: Dict[str, Any],
    *,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalize one AI trade and attach its model, market and replay identity."""
    if not isinstance(setup, dict):
        raise TypeError("setup must be a dictionary.")
    record = copy.deepcopy(setup)
    for field_name in ("trade_id", "setup_id", "trade_record_id", "runtime_trade_id"):
        record.pop(field_name, None)

    normalized_run_id = _normalize_ai_run_id(run_id if run_id is not None else record.get("run_id"))
    if normalized_run_id is not None:
        record["run_id"] = normalized_run_id

    record["source"] = "AI"
    record["trade_source"] = "ai"
    record["market"] = identity.market
    record["model_filename"] = model_filename

    trade_key = record.get("trade_key")
    if trade_key is None:
        trade_key = _ai_trade_key(record, identity.market, model_filename)
    if trade_key is not None:
        record["trade_key"] = str(trade_key)

    return record


def _find_ai_record_index(
    records: List[Dict[str, Any]],
    record: Dict[str, Any],
    *,
    run_id: Optional[str],
) -> Optional[int]:
    """Find an existing AI record by stable ID or replay idempotency key."""
    requested_id = _parse_setup_id(record.get("id"))
    if requested_id is not None:
        for index, existing in enumerate(records):
            if _parse_setup_id(existing.get("id")) == requested_id:
                return index

    trade_key = record.get("trade_key")
    if trade_key:
        for index in range(len(records) - 1, -1, -1):
            existing = records[index]
            if existing.get("trade_key") != trade_key:
                continue
            existing_run_id = _normalize_ai_run_id(existing.get("run_id"))
            if existing_run_id == run_id:
                return index
    return None


def _upsert_ai_record(
    records: List[Dict[str, Any]],
    incoming: Dict[str, Any],
    *,
    run_id: Optional[str],
) -> Dict[str, Any]:
    """Insert or update one AI record while preserving its stable archive ID."""
    existing_index = _find_ai_record_index(records, incoming, run_id=run_id)
    now = datetime.now(timezone.utc).isoformat()

    if existing_index is None:
        merged = copy.deepcopy(incoming)
        merged["id"] = _next_trading_setup_id(records)
        merged.setdefault("created_at", now)
        merged["updated_at"] = now
        records.append(merged)
    else:
        merged = copy.deepcopy(records[existing_index])
        merged.update(copy.deepcopy(incoming))
        merged["id"] = _parse_setup_id(records[existing_index].get("id"))
        merged.setdefault("created_at", now)
        merged["updated_at"] = now
        records[existing_index] = merged

    if run_id is not None:
        run_ids = merged.get("run_ids")
        if not isinstance(run_ids, list):
            run_ids = []
        run_ids = [str(value) for value in run_ids if value is not None]
        if run_id not in run_ids:
            run_ids.append(run_id)
        merged["run_id"] = run_id
        merged["run_ids"] = run_ids

    return copy.deepcopy(merged)


def load_ai_setups(
    identity: ClientIdentity,
    model_filename: str,
    *,
    run_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load AI trades for one exact market/model pair, optionally one replay run."""
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    filename = _validate_ai_model_filename(identity, model_filename)
    path = ai_setup_file_path(identity, filename)
    legacy_path = _legacy_ai_setup_file_path(identity, filename)
    _migrate_legacy_ai_setup_archive(
        path,
        legacy_path,
        identity=identity,
        model_filename=filename,
    )
    normalized_run_id = _normalize_ai_run_id(run_id)
    records = _read_ai_setup_file(path, identity=identity, model_filename=filename)
    if normalized_run_id is not None:
        records = [record for record in records if record.get("run_id") == normalized_run_id]
    return copy.deepcopy(records)


def save_ai_setup(
    identity: ClientIdentity,
    model_filename: str,
    setup: Dict[str, Any],
    *,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update one AI trade without duplicating an identical replay decision."""
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    filename = _validate_ai_model_filename(identity, model_filename)
    normalized_run_id = _normalize_ai_run_id(run_id if run_id is not None else setup.get("run_id") if isinstance(setup, dict) else None)
    path = ai_setup_file_path(identity, filename, create_parent=True)
    legacy_path = _legacy_ai_setup_file_path(identity, filename)
    _migrate_legacy_ai_setup_archive(
        path,
        legacy_path,
        identity=identity,
        model_filename=filename,
    )
    incoming = _prepare_ai_record(identity, filename, setup, run_id=normalized_run_id)

    with _get_file_lock(path):
        records = _read_ai_setup_file(path, identity=identity, model_filename=filename)
        saved = _upsert_ai_record(records, incoming, run_id=normalized_run_id)
        _write_ai_setup_file(
            path,
            records,
            identity=identity,
            model_filename=filename,
        )
    return copy.deepcopy(saved)


def save_ai_setups(
    identity: ClientIdentity,
    model_filename: str,
    setups: List[Dict[str, Any]],
    *,
    run_id: Optional[str] = None,
    replace_run: bool = False,
    replace_all: bool = False,
) -> None:
    """Upsert a batch of AI trades while preserving prior runs by default.

    Set replace_run=True with run_id to replace only that run. The destructive
    replace_all=True option is explicit and must not be combined with replace_run.
    """
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    if not isinstance(setups, list):
        raise TypeError("setups must be a list.")
    if replace_run and replace_all:
        raise ValueError("replace_run and replace_all cannot both be enabled.")

    filename = _validate_ai_model_filename(identity, model_filename)
    normalized_run_id = _normalize_ai_run_id(run_id)
    if replace_run and normalized_run_id is None:
        raise ValueError("run_id is required when replace_run=True.")

    path = ai_setup_file_path(identity, filename, create_parent=True)
    legacy_path = _legacy_ai_setup_file_path(identity, filename)
    _migrate_legacy_ai_setup_archive(
        path,
        legacy_path,
        identity=identity,
        model_filename=filename,
    )

    prepared = [
        _prepare_ai_record(identity, filename, setup, run_id=normalized_run_id)
        for setup in setups
    ]
    with _get_file_lock(path):
        records = _read_ai_setup_file(path, identity=identity, model_filename=filename)
        if replace_all:
            records = []
        elif replace_run:
            records = [record for record in records if record.get("run_id") != normalized_run_id]

        for incoming in prepared:
            effective_run_id = _normalize_ai_run_id(incoming.get("run_id"))
            _upsert_ai_record(records, incoming, run_id=effective_run_id)

        _write_ai_setup_file(
            path,
            records,
            identity=identity,
            model_filename=filename,
        )


def delete_ai_setup(
    identity: ClientIdentity,
    model_filename: str,
    setup_id: int,
    *,
    run_id: Optional[str] = None,
) -> bool:
    """Delete one AI trade from one market/model archive, optionally within one run."""
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")
    filename = _validate_ai_model_filename(identity, model_filename)
    parsed_setup_id = _parse_setup_id(setup_id)
    if parsed_setup_id is None:
        return False
    normalized_run_id = _normalize_ai_run_id(run_id)
    path = ai_setup_file_path(identity, filename)
    legacy_path = _legacy_ai_setup_file_path(identity, filename)
    _migrate_legacy_ai_setup_archive(
        path,
        legacy_path,
        identity=identity,
        model_filename=filename,
    )

    with _get_file_lock(path):
        records = _read_ai_setup_file(path, identity=identity, model_filename=filename)
        for index, record in enumerate(records):
            if _parse_setup_id(record.get("id")) != parsed_setup_id:
                continue
            if normalized_run_id is not None and record.get("run_id") != normalized_run_id:
                continue
            del records[index]
            _write_ai_setup_file(
                path,
                records,
                identity=identity,
                model_filename=filename,
            )
            return True
    return False


def list_ai_setup_runs(
    identity: ClientIdentity,
    model_filename: str,
) -> List[Dict[str, Any]]:
    """Return summaries for historical replay runs stored with one model."""
    records = load_ai_setups(identity, model_filename)
    grouped: Dict[str, Dict[str, Any]] = {}
    for record in records:
        run_id = _normalize_ai_run_id(record.get("run_id")) or "legacy"
        summary = grouped.setdefault(
            run_id,
            {
                "run_id": None if run_id == "legacy" else run_id,
                "model_filename": model_filename,
                "market": identity.market,
                "trade_count": 0,
                "open_count": 0,
                "closed_count": 0,
                "first_decision_time": None,
                "last_decision_time": None,
            },
        )
        summary["trade_count"] += 1
        status = str(record.get("status", record.get("result", ""))).upper()
        if status in {"OPEN", "ACTIVE"}:
            summary["open_count"] += 1
        else:
            summary["closed_count"] += 1
        decision_time = _manual_parse_timestamp(
            record.get("decision_time", record.get("entry_time", record.get("opened_at")))
        )
        if decision_time is not None:
            current_first = summary["first_decision_time"]
            current_last = summary["last_decision_time"]
            summary["first_decision_time"] = decision_time if current_first is None else min(current_first, decision_time)
            summary["last_decision_time"] = decision_time if current_last is None else max(current_last, decision_time)
    return sorted(
        grouped.values(),
        key=lambda item: (item.get("first_decision_time") or 0, str(item.get("run_id") or "")),
    )


# ============================================================================
# VALUE AND TIMESTAMP NORMALIZATION
# ============================================================================

def _manual_parse_timestamp(value: Any) -> Optional[int]:
    """Convert supported Unix, millisecond and ISO-8601 timestamps to UTC seconds."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        if abs(number) > 10_000_000_000:
            number /= 1000.0
        return int(number)

    text = str(value).strip()
    if not text:
        return None

    numeric_text = text.replace(",", "")
    try:
        number = float(numeric_text)
        if math.isfinite(number):
            if abs(number) > 10_000_000_000:
                number /= 1000.0
            return int(number)
    except (TypeError, ValueError, OverflowError):
        pass

    normalized = text.replace(" UTC", "+00:00")
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return int(parsed.astimezone(timezone.utc).timestamp())
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _finite_number(value: Any) -> Optional[float]:
    """Return a finite float for a valid numeric setup value."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _manual_setup_value(
    setup: Dict[str, Any],
    key: str,
    geometry_key: str,
) -> Optional[float]:
    """Read a numeric trade price from a direct field or normalized geometry."""
    if not isinstance(setup, dict):
        return None

    direct_value = _finite_number(setup.get(key))
    if direct_value is not None:
        return direct_value

    geometry = setup.get("trade_geometry")
    if not isinstance(geometry, dict):
        return None

    point = geometry.get(geometry_key)
    if not isinstance(point, dict):
        return None

    return _finite_number(point.get("price"))


def _first_timestamp(setup: Dict[str, Any], keys: tuple[str, ...]) -> Optional[int]:
    """Return the first valid timestamp found in an ordered list of fields."""
    for key in keys:
        timestamp = _manual_parse_timestamp(setup.get(key))
        if timestamp is not None:
            return timestamp
    return None


def _manual_setup_time(setup: Dict[str, Any]) -> Optional[int]:
    """Resolve the actual setup entry time from supported legacy and current fields."""
    if not isinstance(setup, dict):
        return None

    direct_time = _first_timestamp(
        setup,
        ("entry_candle", "entry_candle_time", "entry_time", "opened_at"),
    )
    if direct_time is not None:
        return direct_time

    geometry = setup.get("trade_geometry")
    if isinstance(geometry, dict):
        entry_point = geometry.get("entry")
        if isinstance(entry_point, dict):
            for field_name in ("time", "timestamp", "candle_time"):
                timestamp = _manual_parse_timestamp(entry_point.get(field_name))
                if timestamp is not None:
                    return timestamp

    return _first_timestamp(setup, ("breakout_time",))


def _manual_setup_end_time(setup: Dict[str, Any]) -> Optional[int]:
    """Read the actual trade end time from the main setup record."""
    if not isinstance(setup, dict):
        return None

    return _first_timestamp(setup, ("end_time",))


def _manual_setup_prediction_time(setup: Dict[str, Any]) -> Optional[int]:
    """Return the explicitly recorded prediction timestamp, if available."""
    if not isinstance(setup, dict):
        return None
    return _first_timestamp(setup, ("predicted_at", "prediction_time"))


def _manual_setup_probability(setup: Dict[str, Any]) -> Optional[float]:
    """Read entry probability as a fraction while accepting percentage input."""
    if not isinstance(setup, dict):
        return None
    value = setup.get(PROBABILITY_FIELD)
    if value is None:
        value = setup.get("probability_percent")
        if value is not None:
            number = _finite_number(value)
            if number is None or not 0.0 <= number <= 100.0:
                return None
            return number / 100.0
    number = _finite_number(value)
    if number is None:
        return None
    if 0.0 <= number <= 1.0:
        return number
    if 1.0 < number <= 100.0:
        return number / 100.0
    return None


def _manual_setup_outcome(setup: Dict[str, Any]) -> Optional[str]:
    """Read the finalized trade outcome from the setup archive."""
    if not isinstance(setup, dict):
        return None

    value = setup.get(OUTCOME_FIELD)

    if value is None or str(value).strip() == "":
        return None

    if isinstance(value, bool):
        raise SetupValidationError("Invalid actual_outcome value.")

    outcome = str(value).strip().upper()

    if outcome in {"1", "1.0"}:
        outcome = "TP"
    elif outcome in {"0", "0.0"}:
        outcome = "SL"

    if outcome not in {"TP", "SL", "AMBIGUOUS"}:
        raise SetupValidationError(
            f"Invalid actual_outcome value: {value}"
        )

    return outcome

# ============================================================================
# TIMELINE ADAPTERS
# ============================================================================

def setup_to_timeline_record(setup: Dict[str, Any]) -> Dict[str, Any]:
    """Convert one saved Learning setup into the timeline setup-record format."""
    if not isinstance(setup, dict):
        raise TypeError("setup must be a dictionary.")

    entry_time = _manual_setup_time(setup)
    if entry_time is None:
        raise SetupValidationError(
            "A setup needs a valid entry timestamp before it can enter the timeline."
        )

    record = copy.deepcopy(setup)

    current_id = _parse_setup_id(record.get("id"))
    if current_id is None:
        raise SetupValidationError(
            "A saved setup must contain a valid dynamic id."
        )

    record["id"] = current_id

    obsolete_fields = (
        "setup_id",
        "trade_id",
        "trade_record_id",
        "runtime_trade_id",
        "exit_time",
        "outcome_known_at",
        "outcome_source",
    )

    for field_name in obsolete_fields:
        record.pop(field_name, None)

    record["entry_time"] = entry_time
    record["entry_candle_time"] = entry_time

    prediction_time = _manual_setup_prediction_time(record)
    if prediction_time is not None:
        if prediction_time > entry_time:
            raise SetupValidationError(
                "predicted_at cannot be later than the setup entry time."
            )
        record["predicted_at"] = prediction_time

    probability = _manual_setup_probability(record)
    if probability is not None:
        record[PROBABILITY_FIELD] = probability

    end_time = _manual_setup_end_time(record)
    if end_time is not None:
        if end_time < entry_time:
            raise SetupValidationError(
                "Trade end time cannot precede entry time."
            )
        record["end_time"] = end_time

    outcome = _manual_setup_outcome(record)
    record[OUTCOME_FIELD] = outcome

    if outcome is not None and end_time is None:
        raise SetupValidationError(
            "A finalized trade outcome requires end_time."
        )

    return record

def setups_to_timeline_records(
    setups: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert valid saved setups into timeline records in entry-time order."""
    if not isinstance(setups, list):
        raise TypeError("setups must be a list.")

    records = [setup_to_timeline_record(setup) for setup in setups]
    records.sort(
        key=lambda item: (
            int(item["entry_time"]),
            int(item["id"]),
        )
    )
    return records


# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "SETUP_SCHEMA_VERSION",
    "AI_SETUP_SCHEMA_VERSION",
    "AI_SETUP_OUTCOMES",
    "VALID_RR_MODES",
    "PROBABILITY_FIELD",
    "OUTCOME_FIELD",
    "SetupStorageError",
    "SetupValidationError",
    "identity_to_dict",
    "setup_file_path",
    "ai_setup_file_path",
    "load_learning_setups",
    "get_trading_setups",
    "save_learning_setup",
    "save_trading_setup",
    "delete_learning_setup",
    "delete_trading_setup",
    "load_ai_setups",
    "save_ai_setup",
    "save_ai_setups",
    "delete_ai_setup",
    "list_ai_setup_runs",
    "setup_to_timeline_record",
    "setups_to_timeline_records",
    "_trading_setup_path",
    "_load_trading_setups",
    "_save_trading_setups",
    "_next_trading_setup_id",
    "_parse_setup_id",
    "_manual_parse_timestamp",
    "_manual_setup_value",
    "_manual_setup_time",
    "_manual_setup_end_time",
    "_manual_setup_prediction_time",
    "_manual_setup_probability",
    "_manual_setup_outcome",
]
