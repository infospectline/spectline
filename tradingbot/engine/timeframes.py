"""Central timeframe planning and coarse-to-fine candle selection."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    from .settings import SUPPORTED_TIMEFRAMES, TIMEFRAME_SECONDS
except ImportError:
    from engine.settings import SUPPORTED_TIMEFRAMES, TIMEFRAME_SECONDS


# ============================================================================
# MODULE CONFIGURATION
# ============================================================================

TIMEFRAME_PLAN_VERSION = 1
MAX_TIMEFRAMES_PER_BOT = 3
SETUP_TIMEFRAME_FIELD = "setup_timeframe"
ENTRY_TIMEFRAME_FIELD = "entry_timeframe"
RESOLUTION_TIMEFRAME_FIELD = "resolution_timeframe"
TIMEFRAME_FIELDS = (
    SETUP_TIMEFRAME_FIELD,
    ENTRY_TIMEFRAME_FIELD,
    RESOLUTION_TIMEFRAME_FIELD,
)


# ============================================================================
# ERRORS AND DATA TYPES
# ============================================================================

class TimeframeError(RuntimeError):
    """Base exception for timeframe planning and candle selection."""


class TimeframeConfigurationError(TimeframeError, ValueError):
    """Raised when setup timeframe configuration is missing or invalid."""


class TimeframeLimitError(TimeframeConfigurationError):
    """Raised when a TradingBot uses more than the allowed timeframe count."""


@dataclass(frozen=True)
class TimeframePlan:
    """Normalized coarse-to-fine timeframe plan for one TradingBot."""

    timeframes: Tuple[str, ...]
    setup_timeframe: str
    entry_timeframe: str
    precise_timeframe: Optional[str]
    configuration_id: str
    source_path: Optional[str] = None

    @property
    def count(self) -> int:
        return len(self.timeframes)

    @property
    def flow(self) -> Tuple[str, ...]:
        return self.timeframes

    @property
    def effective_entry_timeframe(self) -> str:
        """Return the timeframe where the final entry check is performed."""
        return self.precise_timeframe or self.entry_timeframe

    @property
    def check_timeframe(self) -> Optional[str]:
        """Return the intermediate confirmation timeframe for a three-step plan."""
        return self.entry_timeframe if self.precise_timeframe is not None else None

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible representation of this plan."""
        return {
            "version": TIMEFRAME_PLAN_VERSION,
            "configuration_id": self.configuration_id,
            "timeframes": list(self.timeframes),
            "count": self.count,
            "setup_timeframe": self.setup_timeframe,
            "entry_timeframe": self.entry_timeframe,
            "precise_timeframe": self.precise_timeframe,
            "effective_entry_timeframe": self.effective_entry_timeframe,
            "flow": list(self.flow),
            "source_path": self.source_path,
        }


# ============================================================================
# TIMEFRAME NORMALIZATION
# ============================================================================

def normalize_timeframe(value: Any) -> str:
    """Normalize and validate a timeframe supported by the active runtime."""
    normalized = str(value or "").strip().upper()
    if not normalized:
        raise TimeframeConfigurationError("A timeframe value is empty.")

    supported = set(SUPPORTED_TIMEFRAMES)
    if normalized not in supported:
        raise TimeframeConfigurationError(
            f"Unsupported timeframe '{normalized}'. Supported timeframe values are: "
            + ", ".join(SUPPORTED_TIMEFRAMES)
            + "."
        )

    duration = TIMEFRAME_SECONDS.get(normalized)
    if duration is None or int(duration) <= 0:
        raise TimeframeConfigurationError(
            f"Timeframe '{normalized}' has no valid duration configured."
        )
    return normalized


def normalize_timeframes(values: Iterable[Any]) -> Tuple[str, ...]:
    """Return unique timeframe values sorted from the largest to the smallest."""
    if isinstance(values, (str, bytes)):
        values = (values,)

    unique = {normalize_timeframe(value) for value in values if value is not None}
    if not unique:
        raise TimeframeConfigurationError(
            "No supported timeframe was found in the TradingBot setup archive."
        )

    return tuple(
        sorted(
            unique,
            key=lambda timeframe: int(TIMEFRAME_SECONDS[timeframe]),
            reverse=True,
        )
    )


# ============================================================================
# SETUP ARCHIVE READING
# ============================================================================


def extract_setup_timeframes(setup_records: Sequence[Any]) -> Tuple[str, ...]:
    """Collect unique timeframe values from all Learning setup records.

    The supported source fields match engine.data.UserSetup:
    setup_timeframe, entry_timeframe and optional resolution_timeframe.
    A resolution timeframe may also be stored inside trade_geometry.
    """
    if isinstance(setup_records, (str, bytes)) or not isinstance(setup_records, Sequence):
        raise TimeframeConfigurationError(
            "The Learning setup archive must contain a JSON list of setup records."
        )

    discovered: List[str] = []
    invalid_entries: List[str] = []

    for index, record in enumerate(setup_records, start=1):
        if not isinstance(record, Mapping):
            invalid_entries.append(f"record {index} is not a JSON object")
            continue

        raw_values = [
            record.get(SETUP_TIMEFRAME_FIELD),
            record.get(ENTRY_TIMEFRAME_FIELD),
            record.get(RESOLUTION_TIMEFRAME_FIELD),
        ]

        geometry = record.get("trade_geometry")
        if raw_values[2] in (None, "") and isinstance(geometry, Mapping):
            raw_values[2] = geometry.get(RESOLUTION_TIMEFRAME_FIELD)

        for field_name, value in zip(TIMEFRAME_FIELDS, raw_values):
            if value in (None, ""):
                continue
            try:
                discovered.append(normalize_timeframe(value))
            except TimeframeConfigurationError as error:
                setup_id = record.get("id", index)
                invalid_entries.append(
                    f"setup {setup_id}, {field_name}: {error}"
                )

    if invalid_entries:
        raise TimeframeConfigurationError(
            "Invalid timeframe data in the Learning setup archive: "
            + "; ".join(invalid_entries[:10])
            + ("; ..." if len(invalid_entries) > 10 else "")
        )

    return normalize_timeframes(discovered)


def _resolve_setup_archive_path(
    identity: Any,
    setups_path: Optional[Any],
) -> Path:
    if setups_path is not None:
        path = Path(setups_path).expanduser().resolve()
    else:
        if identity is None:
            raise TimeframeConfigurationError(
                "A TradingBot identity or an explicit setups.json path is required."
            )
        try:
            from client import get_learning_setups_path
        except ImportError:
            try:
                from ..client import get_learning_setups_path
            except ImportError as error:
                raise TimeframeConfigurationError(
                    "The client path resolver is unavailable; provide setups_path explicitly."
                ) from error

        path = Path(get_learning_setups_path(identity)).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Learning setup archive was not found: {path}")
    return path


def load_setup_records(
    identity: Any = None,
    *,
    setups_path: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], Path]:
    """Load raw Learning setup records for one TradingBot from its JSON archive."""
    path = _resolve_setup_archive_path(identity, setups_path)
    try:
        with path.open("r", encoding="utf-8") as file_object:
            raw_data = json.load(file_object)
    except json.JSONDecodeError as error:
        raise TimeframeConfigurationError(
            f"Learning setup JSON is malformed at line {error.lineno}, "
            f"column {error.colno}: {path}"
        ) from error
    except OSError as error:
        raise OSError(f"Could not read Learning setup archive: {path}") from error

    if not isinstance(raw_data, list):
        raise TimeframeConfigurationError(
            f"Learning setup archive must contain a JSON list: {path}"
        )

    malformed = [
        str(index)
        for index, item in enumerate(raw_data, start=1)
        if not isinstance(item, dict)
    ]
    if malformed:
        raise TimeframeConfigurationError(
            "Learning setup archive contains non-object records at indexes: "
            + ", ".join(malformed[:20])
            + (", ..." if len(malformed) > 20 else "")
        )

    return raw_data, path


# ============================================================================
# TIMEFRAME PLAN CREATION
# ============================================================================

def build_timeframe_plan(
    timeframes: Iterable[Any],
    *,
    source_path: Optional[Any] = None,
) -> TimeframePlan:
    """Build a validated one-, two- or three-level coarse-to-fine plan."""
    ordered = normalize_timeframes(timeframes)
    if len(ordered) > MAX_TIMEFRAMES_PER_BOT:
        raise TimeframeLimitError(
            f"Training stopped: the TradingBot uses {len(ordered)} unique timeframes "
            f"({', '.join(ordered)}). The maximum allowed is "
            f"{MAX_TIMEFRAMES_PER_BOT}."
        )

    setup_timeframe = ordered[0]
    entry_timeframe = ordered[1] if len(ordered) >= 2 else setup_timeframe
    precise_timeframe = ordered[2] if len(ordered) == 3 else None

    plan_payload = {
        "version": TIMEFRAME_PLAN_VERSION,
        "timeframes": list(ordered),
        "setup_timeframe": setup_timeframe,
        "entry_timeframe": entry_timeframe,
        "precise_timeframe": precise_timeframe,
    }
    digest = hashlib.sha256(
        json.dumps(
            plan_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:20]

    resolved_source = (
        str(Path(source_path).expanduser().resolve())
        if source_path is not None
        else None
    )

    return TimeframePlan(
        timeframes=ordered,
        setup_timeframe=setup_timeframe,
        entry_timeframe=entry_timeframe,
        precise_timeframe=precise_timeframe,
        configuration_id=f"TFP{TIMEFRAME_PLAN_VERSION}-{digest}",
        source_path=resolved_source,
    )


def build_timeframe_plan_from_setups(
    setup_records: Sequence[Any],
    *,
    source_path: Optional[Any] = None,
) -> TimeframePlan:
    """Build a plan from the unique timeframe used across all setup records."""
    discovered = extract_setup_timeframes(setup_records)
    return build_timeframe_plan(discovered, source_path=source_path)


def load_timeframe_plan(
    identity: Any = None,
    *,
    setups_path: Optional[Any] = None,
) -> TimeframePlan:
    """Load setups.json and return its validated coarse-to-fine timeframe plan."""
    records, path = load_setup_records(identity, setups_path=setups_path)
    return build_timeframe_plan_from_setups(records, source_path=path)


# ============================================================================
# CANDLE WINDOW CALCULATIONS
# ============================================================================

def timeframe_candle_count(parent_timeframe: Any, child_timeframe: Any) -> int:
    """Return the number of complete child candles inside one parent candle."""
    parent = normalize_timeframe(parent_timeframe)
    child = normalize_timeframe(child_timeframe)
    parent_seconds = int(TIMEFRAME_SECONDS[parent])
    child_seconds = int(TIMEFRAME_SECONDS[child])

    if child_seconds > parent_seconds:
        raise TimeframeConfigurationError(
            f"Child timeframe {child} is larger than parent timeframe {parent}."
        )
    if parent_seconds % child_seconds != 0:
        raise TimeframeConfigurationError(
            f"{child} does not divide evenly into {parent}; a fixed candle count cannot be calculated."
        )
    return parent_seconds // child_seconds


def _timestamp_seconds(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, (int, float)):
        number = float(value)
        if not number.is_integer():
            number = int(number)
        if abs(number) >= 100_000_000_000:
            number = number / 1000.0
        return int(number)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            numeric = float(text)
        except ValueError:
            normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError:
                return None
        else:
            if abs(numeric) >= 100_000_000_000:
                numeric /= 1000.0
            return int(numeric)
    else:
        return None

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        return int(parsed.astimezone(timezone.utc).timestamp())
    except (OverflowError, OSError, ValueError):
        return None


def _candle_open_time(candle: Any) -> Optional[int]:
    if isinstance(candle, Mapping):
        for field_name in ("time", "timestamp", "open_time", "candle_time"):
            if field_name in candle:
                parsed = _timestamp_seconds(candle.get(field_name))
                if parsed is not None:
                    return parsed
        return None

    for field_name in ("time", "timestamp", "open_time", "candle_time"):
        parsed = _timestamp_seconds(getattr(candle, field_name, None))
        if parsed is not None:
            return parsed
    return _timestamp_seconds(candle)


def select_child_candles(
    parent_start_time: Any,
    parent_timeframe: Any,
    child_candles: Sequence[Any],
    child_timeframe: Any,
    *,
    as_of_time: Optional[Any] = None,
) -> List[Any]:
    """Select only fully closed child candles inside one parent candle window.

    Candle timestamps are interpreted as candle opening times. The default
    upper boundary is the parent candle close. When as_of_time is supplied,
    only child candles that had fully closed by that point are returned.
    """
    parent = normalize_timeframe(parent_timeframe)
    child = normalize_timeframe(child_timeframe)
    child_count = timeframe_candle_count(parent, child)

    parent_start = _timestamp_seconds(parent_start_time)
    if parent_start is None:
        parent_start = _candle_open_time(parent_start_time)
    if parent_start is None:
        raise TimeframeConfigurationError(
            "parent_start_time must be a valid Unix timestamp, datetime, ISO timestamp or candle."
        )

    parent_seconds = int(TIMEFRAME_SECONDS[parent])
    child_seconds = int(TIMEFRAME_SECONDS[child])
    parent_end = parent_start + parent_seconds
    cutoff = parent_end

    if as_of_time is not None:
        as_of = _timestamp_seconds(as_of_time)
        if as_of is None:
            raise TimeframeConfigurationError(
                "as_of_time must be a valid Unix timestamp, datetime or ISO timestamp."
            )
        cutoff = min(parent_end, as_of)

    if cutoff <= parent_start:
        return []

    selected: List[Tuple[int, Any]] = []
    for candle in child_candles:
        candle_open = _candle_open_time(candle)
        if candle_open is None:
            continue
        candle_close = candle_open + child_seconds
        if candle_open < parent_start:
            continue
        if candle_close > cutoff:
            continue
        selected.append((candle_open, candle))

    selected.sort(key=lambda item: item[0])
    selected_times = [item[0] for item in selected]
    if len(selected_times) != len(set(selected_times)):
        raise TimeframeConfigurationError(
            f"The selected {child} window contains duplicate candle timestamps."
        )
    result = [candle for _, candle in selected]

    if len(result) > child_count:
        raise TimeframeConfigurationError(
            f"The selected {child} window contains more than {child_count} candles. "
            "Check for duplicate or overlapping child candles."
        )
    return result


# ============================================================================
# COMMAND LINE LOGGING
# ============================================================================

def log_timeframe_plan(
    plan: TimeframePlan,
    *,
    prefix: str = "[TRAIN][TIMEFRAMES]",
) -> None:
    """Print one concise timeframe summary to the main training console."""
    print(
        f"{prefix} count={plan.count}/{MAX_TIMEFRAMES_PER_BOT} | "
        f"setup={plan.setup_timeframe} | "
        f"entry={plan.entry_timeframe} | "
        f"precise={plan.precise_timeframe or 'not used'}",
        flush=True,
    )
    print(
        f"{prefix} flow={' -> '.join(plan.flow)} | "
        f"plan_id={plan.configuration_id}",
        flush=True,
    )


# ============================================================================
# PUBLIC API
# ============================================================================

__all__ = [
    "MAX_TIMEFRAMES_PER_BOT",
    "TIMEFRAME_PLAN_VERSION",
    "TimeframeError",
    "TimeframeConfigurationError",
    "TimeframeLimitError",
    "TimeframePlan",
    "normalize_timeframe",
    "normalize_timeframes",
    "extract_setup_timeframes",
    "load_setup_records",
    "build_timeframe_plan",
    "build_timeframe_plan_from_setups",
    "load_timeframe_plan",
    "timeframe_candle_count",
    "select_child_candles",
    "log_timeframe_plan",
]
