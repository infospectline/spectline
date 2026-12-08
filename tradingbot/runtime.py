"""Identity-isolated runtime state management for Spectline TradingBots."""

# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import copy
import hashlib
import math
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, cast

try:
    from client import ClientIdentity, normalize_timeframe
except ImportError:
    from .client import ClientIdentity, normalize_timeframe


# ============================================================================
# DEFAULTS
# ============================================================================

DEFAULT_TIMEFRAME = "H1"
DEFAULT_STARTING_BALANCE = 100_000.0
DEFAULT_LAST_MODEL_ENTRY_INDEX = -10_000_000
DEFAULT_RUNTIME_STATUS = "idle"
MAX_STARTUP_PROGRESS = 100


# ============================================================================
# VALIDATION HELPERS
# ============================================================================

def _finite_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Return a finite float or the supplied default."""
    if value is None or isinstance(value, bool):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _timestamp_seconds(value: Any) -> Optional[int]:
    """Normalize supported numeric timestamp values to integer seconds."""
    number = _finite_float(value)
    if number is None or number < 0:
        return None
    return int(number)


def _candle_timestamp(candle: Any) -> Optional[int]:
    """Read a candle timestamp from a mapping or an object."""
    if isinstance(candle, Mapping):
        value = candle.get("time", candle.get("timestamp"))
    else:
        value = getattr(candle, "time", getattr(candle, "timestamp", None))
    return _timestamp_seconds(value)


def _copy_mapping(value: Any, field_name: str) -> Dict[str, Any]:
    """Validate and copy a mapping without retaining caller-owned containers."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping.")
    return copy.deepcopy(dict(value))


def _normalize_model_filename(value: Any) -> str:
    """Validate a model filename without accepting an arbitrary filesystem path."""
    if value is None:
        raise ValueError("A model filename is required.")
    filename = str(value).strip()
    if (
        not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,240}\.pth", filename, re.IGNORECASE)
    ):
        raise ValueError("model_filename must be a safe .pth filename, not a path.")
    return filename


def _validate_identity_match(
    candidate: Mapping[str, Any],
    identity: ClientIdentity,
) -> None:
    """Reject candidate metadata that explicitly belongs to another identity."""
    expected = identity.as_dict()
    aliases = {
        "user_id": ("user_id", "customer_id", "customer"),
        "market": ("market", "symbol"),
        "strategy_id": ("strategy_id", "strategy"),
        "tradingbot_id": ("tradingbot_id", "tradingbot", "bot_id"),
    }
    for canonical_name, names in aliases.items():
        supplied = next(
            (candidate[name] for name in names if name in candidate and candidate[name] is not None),
            None,
        )
        if supplied is None:
            continue
        if str(supplied).strip() != str(expected[canonical_name]).strip():
            raise ValueError(
                f"Candidate {canonical_name} does not match the runtime identity."
            )


def _normalize_candle_sequence(
    candles: Sequence[Any],
    *,
    require_chronological: bool,
) -> List[Any]:
    """Copy a candle sequence and optionally validate chronological ordering."""
    if isinstance(candles, (str, bytes)) or not isinstance(candles, Sequence):
        raise TypeError("candles must be a sequence.")

    result = list(candles)
    if not require_chronological:
        return result

    previous_timestamp: Optional[int] = None
    for index, candle in enumerate(result):
        timestamp = _candle_timestamp(candle)
        if timestamp is None:
            raise ValueError(f"Candle at index {index} has no valid timestamp.")
        if previous_timestamp is not None and timestamp <= previous_timestamp:
            raise ValueError("Candle timestamps must be strictly increasing.")
        previous_timestamp = timestamp
    return result


# ============================================================================
# TIMEFRAME SESSION STATE
# ============================================================================

@dataclass
class TradingSessionState:
    """Trading, analysis and replay state for one TradingBot timeframe."""

    current_index: int = 0
    running: bool = False
    trading_enabled: bool = True

    balance: float = DEFAULT_STARTING_BALANCE
    peak_equity: float = DEFAULT_STARTING_BALANCE

    open_trade: Optional[Dict[str, Any]] = None
    trade_history: List[Dict[str, Any]] = field(default_factory=list)
    last_trade_result: Optional[str] = None

    major_levels: List[Dict[str, Any]] = field(default_factory=list)
    cached_strategy_levels: List[Dict[str, Any]] = field(default_factory=list)
    last_level_calculation_index: int = -1
    blocked_trade_zone: Optional[Dict[str, Any]] = None
    zigzag_filter: Optional[Dict[str, Any]] = None
    blocked_trades: int = 0
    blocked_trade_signal: bool = False

    analysis_status: str = DEFAULT_RUNTIME_STATUS
    analysis_started: bool = False
    analysis_completed: bool = False
    analysis_phase: str = DEFAULT_RUNTIME_STATUS

    model_available: bool = False
    model_info: Dict[str, Any] = field(default_factory=dict)
    last_training_info: Dict[str, Any] = field(default_factory=dict)
    last_model_signal: Optional[Dict[str, Any]] = None
    last_model_entry_index: int = DEFAULT_LAST_MODEL_ENTRY_INDEX

    pending_setup: Optional[Dict[str, Any]] = None
    last_prediction: Optional[Dict[str, Any]] = None
    prediction_history: List[Dict[str, Any]] = field(default_factory=list)
    last_prediction_time: Optional[int] = None

    def reset(self, starting_balance: float = DEFAULT_STARTING_BALANCE) -> None:
        """Reset session trading and replay state while preserving model metadata."""
        starting = _finite_float(starting_balance)
        if starting is None or starting <= 0:
            raise ValueError("starting_balance must be a positive finite number.")

        self.current_index = 0
        self.running = False
        self.trading_enabled = True
        self.balance = float(starting)
        self.peak_equity = float(starting)
        self.open_trade = None
        self.trade_history = []
        self.last_trade_result = None
        self.major_levels = []
        self.cached_strategy_levels = []
        self.last_level_calculation_index = -1
        self.blocked_trade_zone = None
        self.zigzag_filter = None
        self.blocked_trades = 0
        self.blocked_trade_signal = False
        self.analysis_status = DEFAULT_RUNTIME_STATUS
        self.analysis_started = False
        self.analysis_completed = False
        self.analysis_phase = DEFAULT_RUNTIME_STATUS
        self.last_model_signal = None
        self.last_model_entry_index = DEFAULT_LAST_MODEL_ENTRY_INDEX
        self.pending_setup = None
        self.last_prediction = None
        self.prediction_history = []
        self.last_prediction_time = None

    def pause_if_running(self) -> None:
        """Pause an interrupted replay while preserving its completed state."""
        if self.running:
            self.running = False
        if self.analysis_status == "running":
            self.analysis_status = "paused"
            self.analysis_phase = "paused"

    def set_analysis_state(
        self,
        status: str,
        phase: Optional[str] = None,
        *,
        started: Optional[bool] = None,
        completed: Optional[bool] = None,
    ) -> None:
        """Update analysis lifecycle fields together."""
        normalized_status = str(status).strip().lower()
        if not normalized_status:
            raise ValueError("Analysis status must not be empty.")
        self.analysis_status = normalized_status
        self.analysis_phase = str(phase if phase is not None else normalized_status).strip().lower()
        if started is not None:
            self.analysis_started = bool(started)
        if completed is not None:
            self.analysis_completed = bool(completed)

    def record_prediction(self, prediction: Mapping[str, Any]) -> None:
        """Store a prediction snapshot without modifying its supplied values."""
        payload = _copy_mapping(prediction, "prediction")
        decision_time = _timestamp_seconds(
            payload.get("predicted_at", payload.get("decision_time", payload.get("prediction_time")))
        )
        if decision_time is None:
            raise ValueError("A prediction must contain a valid prediction timestamp.")
        if self.last_prediction_time is not None and decision_time < self.last_prediction_time:
            raise ValueError("Prediction timestamps cannot move backwards within a session.")
        self.last_prediction = payload
        self.last_prediction_time = decision_time
        self.prediction_history.append(payload)


# ============================================================================
# MANUAL ANALYSIS STATE
# ============================================================================

@dataclass
class ManualAnalysisState:
    """Manual-analysis status and results for one TradingBot."""

    analysis_status: str = DEFAULT_RUNTIME_STATUS
    analysis_started: bool = False
    analysis_completed: bool = False
    analysis_phase: str = DEFAULT_RUNTIME_STATUS
    progress: int = 0
    results_source: str = "testing"
    results: Dict[str, Any] = field(default_factory=dict)

    startup_stage: str = "Waiting for analysis"
    startup_progress: int = 0
    startup_message: str = ""

    
    def reset(self, *, preserve_results: bool = False) -> None:
        """Reset manual-analysis state while optionally preserving the last results."""

        # Preserve the last completed result snapshot when requested.
        preserved_results = (
            copy.deepcopy(self.results)
            if preserve_results
            else {}
        )

        preserved_results_source = (
            self.results_source
            if preserve_results and preserved_results
            else "testing"
        )

        self.analysis_status = DEFAULT_RUNTIME_STATUS
        self.analysis_started = False
        self.analysis_completed = False
        self.analysis_phase = DEFAULT_RUNTIME_STATUS
        self.progress = 0

        self.results_source = preserved_results_source
        self.results = preserved_results

        self.startup_stage = "Waiting for analysis"
        self.startup_progress = 0
        self.startup_message = ""


    def update_progress(
        self,
        progress: int,
        *,
        stage: Optional[str] = None,
        message: Optional[str] = None,
    ) -> None:
        """Update progress with bounds suitable for frontend reporting."""
        self.progress = max(0, min(MAX_STARTUP_PROGRESS, int(progress)))
        if stage is not None:
            self.startup_stage = str(stage)
        if message is not None:
            self.startup_message = str(message)

    def as_dict(self) -> Dict[str, Any]:
        """Return an isolated dictionary suitable for a frontend snapshot."""
        return {
            "analysis_status": self.analysis_status,
            "analysis_started": self.analysis_started,
            "analysis_completed": self.analysis_completed,
            "analysis_phase": self.analysis_phase,
            "manual_analysis_progress": self.progress,
            "results_source": self.results_source,
            "manual_analysis_results": copy.deepcopy(self.results),
            "startup_stage": self.startup_stage,
            "startup_progress": self.startup_progress,
            "startup_message": self.startup_message,
        }


# ============================================================================
# AI TESTING ANALYSIS STATE
# ============================================================================

@dataclass
class TestingAnalysisState:
    """Autonomous AI backtest state, kept separate from manual Learning results."""

    selected_model: Optional[str] = None
    market: Optional[str] = None
    model_version: Optional[str] = None
    run_id: Optional[str] = None

    analysis_status: str = DEFAULT_RUNTIME_STATUS
    analysis_started: bool = False
    analysis_completed: bool = False
    analysis_phase: str = DEFAULT_RUNTIME_STATUS
    progress: int = 0
    current_index: int = 0
    total_candles: int = 0
    processed_candles: int = 0

    message: str = ""
    error: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None

    results: Dict[str, Any] = field(default_factory=dict)
    current_trades: List[Dict[str, Any]] = field(default_factory=list)
    prediction_count: int = 0
    last_prediction_time: Optional[int] = None

    @property
    def selected_model_filename(self) -> Optional[str]:
        """Return the selected model filename using the frontend-facing name."""
        return self.selected_model

    @selected_model_filename.setter
    def selected_model_filename(self, value: Optional[str]) -> None:
        if value is None:
            self.selected_model = None
        else:
            self.selected_model = _normalize_model_filename(value)

    @property
    def ai_results(self) -> Dict[str, Any]:
        """Return the last completed AI analysis result snapshot."""
        return copy.deepcopy(self.results)

    def select_model(
        self,
        model_filename: str,
        market: Optional[str] = None,
    ) -> str:
        """Select one safe model filename for the requested market."""
        filename = _normalize_model_filename(model_filename)
        normalized_market = str(market).strip().upper() if market is not None else self.market
        if normalized_market is not None and not normalized_market:
            raise ValueError("market must not be empty.")
        if self.market is not None and normalized_market is not None:
            if normalized_market != str(self.market).strip().upper():
                raise ValueError("The selected model market does not match this runtime.")
        if filename != self.selected_model:
            self.model_version = None
        self.selected_model = filename
        if normalized_market is not None:
            self.market = normalized_market
        return filename

    def reset(
        self,
        *,
        preserve_results: bool = True,
        preserve_selection: bool = True,
    ) -> None:
        """Reset the active AI replay without deleting completed AI results by default."""
        preserved_results = copy.deepcopy(self.results) if preserve_results else {}
        preserved_model = self.selected_model if preserve_selection else None
        preserved_market = self.market if preserve_selection else self.market
        preserved_version = self.model_version if preserve_selection else None

        self.selected_model = preserved_model
        self.market = preserved_market
        self.model_version = preserved_version
        self.run_id = None
        self.analysis_status = DEFAULT_RUNTIME_STATUS
        self.analysis_started = False
        self.analysis_completed = False
        self.analysis_phase = DEFAULT_RUNTIME_STATUS
        self.progress = 0
        self.current_index = 0
        self.total_candles = 0
        self.processed_candles = 0
        self.message = ""
        self.error = None
        self.started_at = None
        self.completed_at = None
        self.results = preserved_results
        self.current_trades = []
        self.prediction_count = 0
        self.last_prediction_time = None

    def start(
        self,
        *,
        total_candles: int,
        model_filename: Optional[str] = None,
        market: Optional[str] = None,
        model_version: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> None:
        """Start a new chart replay while retaining the last completed result."""
        if model_filename is not None:
            self.select_model(model_filename, market)
        elif market is not None:
            normalized_market = str(market).strip().upper()
            if self.market is not None and normalized_market != self.market:
                raise ValueError("The testing market does not match the selected runtime market.")
            self.market = normalized_market
        if not self.selected_model:
            raise ValueError("Select a model before starting AI testing.")
        if isinstance(total_candles, bool) or int(total_candles) < 2:
            raise ValueError("At least two chart candles are required for AI testing.")

        self.run_id = str(run_id).strip() if run_id is not None else None
        self.model_version = str(model_version).strip() if model_version is not None else self.model_version
        self.analysis_status = "running"
        self.analysis_started = True
        self.analysis_completed = False
        self.analysis_phase = "backtest"
        self.progress = 0
        self.current_index = 0
        self.total_candles = int(total_candles)
        self.processed_candles = 0
        self.message = "AI backtest started."
        self.error = None
        self.started_at = time.time()
        self.completed_at = None
        self.current_trades = []
        self.prediction_count = 0
        self.last_prediction_time = None

    def set_analysis_state(
        self,
        status: str,
        phase: Optional[str] = None,
        *,
        started: Optional[bool] = None,
        completed: Optional[bool] = None,
        message: Optional[str] = None,
    ) -> None:
        """Update the AI testing lifecycle fields together."""
        normalized_status = str(status).strip().lower()
        if not normalized_status:
            raise ValueError("Analysis status must not be empty.")
        self.analysis_status = normalized_status
        self.analysis_phase = str(phase if phase is not None else normalized_status).strip().lower()
        if started is not None:
            self.analysis_started = bool(started)
        if completed is not None:
            self.analysis_completed = bool(completed)
        if message is not None:
            self.message = str(message)
        if self.analysis_completed:
            self.progress = 100
            self.completed_at = self.completed_at or time.time()

    def update_progress(
        self,
        progress: Optional[int] = None,
        *,
        current_index: Optional[int] = None,
        total_candles: Optional[int] = None,
        message: Optional[str] = None,
    ) -> int:
        """Update progress from chart position, not from the number of trades."""
        if total_candles is not None:
            if isinstance(total_candles, bool) or int(total_candles) < 0:
                raise ValueError("total_candles must be a non-negative integer.")
            self.total_candles = int(total_candles)
        if current_index is not None:
            if isinstance(current_index, bool) or int(current_index) < 0:
                raise ValueError("current_index must be a non-negative integer.")
            self.current_index = int(current_index)

        if self.total_candles > 0:
            self.processed_candles = min(self.total_candles, max(0, self.current_index + 1))

        if progress is None:
            if self.total_candles <= 1:
                computed = 0 if self.total_candles == 0 else 100
            else:
                computed = int(
                    round(
                        min(max(self.current_index, 0), self.total_candles - 1)
                        / (self.total_candles - 1)
                        * MAX_STARTUP_PROGRESS
                    )
                )
        else:
            if isinstance(progress, bool):
                raise TypeError("progress must be an integer between 0 and 100.")
            computed = int(progress)

        bounded = max(0, min(MAX_STARTUP_PROGRESS, computed))
        if self.analysis_status == "running":
            bounded = max(self.progress, bounded)
        self.progress = bounded
        if message is not None:
            self.message = str(message)
        return self.progress

    def record_prediction(self, prediction: Mapping[str, Any]) -> None:
        """Record one model decision while enforcing chronological timestamps."""
        payload = _copy_mapping(prediction, "prediction")
        decision_time = _timestamp_seconds(
            payload.get("predicted_at", payload.get("decision_time", payload.get("prediction_time")))
        )
        if decision_time is None:
            raise ValueError("A prediction must contain a valid prediction timestamp.")
        if self.last_prediction_time is not None and decision_time < self.last_prediction_time:
            raise ValueError("AI prediction timestamps cannot move backwards within a run.")
        self.last_prediction_time = decision_time
        self.prediction_count += 1

    def record_trade(self, trade: Mapping[str, Any]) -> Dict[str, Any]:
        """Append one AI-generated trade without touching manual Learning trades."""
        payload = _copy_mapping(trade, "trade")
        _validate_identity_market = payload.get("market", payload.get("symbol"))
        if _validate_identity_market is not None and self.market is not None:
            if str(_validate_identity_market).strip().upper() != self.market:
                raise ValueError("AI trade market does not match the active testing market.")
        self.current_trades.append(payload)
        return copy.deepcopy(payload)

    def complete(self, results: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Store the completed AI result independently from MANUAL results."""
        payload = _copy_mapping(results, "results") if results is not None else {}
        if "trades" not in payload:
            payload["trades"] = copy.deepcopy(self.current_trades)
        payload.setdefault("symbol", self.market)
        payload.setdefault("model_filename", self.selected_model)
        payload.setdefault("model_version", self.model_version)
        payload.setdefault("prediction_count", self.prediction_count)
        payload.setdefault("processed_candles", self.processed_candles)
        payload.setdefault("total_candles", self.total_candles)
        self.results = payload
        self.analysis_status = "completed"
        self.analysis_started = True
        self.analysis_completed = True
        self.analysis_phase = "completed"
        self.progress = 100
        if self.total_candles > 0:
            self.current_index = self.total_candles - 1
            self.processed_candles = self.total_candles
        self.message = str(payload.get("message", "AI backtest completed."))
        self.error = None
        self.completed_at = time.time()
        return copy.deepcopy(self.results)

    def fail(self, error: Any) -> None:
        """Record a failed AI analysis without discarding the previous completed result."""
        self.analysis_status = "error"
        self.analysis_phase = "error"
        self.analysis_started = True
        self.analysis_completed = False
        self.error = str(error)
        self.message = self.error
        self.completed_at = time.time()

    def pause(self, message: str = "AI backtest paused.") -> None:
        """Pause an interrupted AI backtest while preserving completed results."""
        if self.analysis_status == "running":
            self.analysis_status = "paused"
            self.analysis_phase = "paused"
            self.analysis_completed = False
            self.message = str(message)

    def clear_results(self) -> None:
        """Explicitly clear the previous completed AI result snapshot."""
        self.results = {}

    def as_dict(self) -> Dict[str, Any]:
        """Return frontend-safe AI testing metadata and a copy of completed results."""
        return {
            "selected_model_filename": self.selected_model,
            "testing_market": self.market,
            "testing_model_version": self.model_version,
            "testing_run_id": self.run_id,
            "testing_analysis_status": self.analysis_status,
            "testing_analysis_started": self.analysis_started,
            "testing_analysis_completed": self.analysis_completed,
            "testing_analysis_phase": self.analysis_phase,
            "testing_analysis_progress": self.progress,
            "testing_progress": self.progress,
            "testing_current_index": self.current_index,
            "testing_total_candles": self.total_candles,
            "testing_processed_candles": self.processed_candles,
            "testing_analysis_message": self.message,
            "testing_analysis_error": self.error,
            "testing_analysis_results": copy.deepcopy(self.results),
            "ai_analysis_results": copy.deepcopy(self.results),
            "testing_current_trades": copy.deepcopy(self.current_trades),
            "testing_prediction_count": self.prediction_count,
            "testing_started_at": self.started_at,
            "testing_completed_at": self.completed_at,
        }


# ============================================================================
# TRADINGBOT RUNTIME CONTEXT
# ============================================================================

@dataclass
class RuntimeContext:
    """All in-memory state belonging to one complete TradingBot identity.

    Market candle archives may be shared as read-only inputs. Mutable session,
    candidate, trade and task state is isolated by the full customer identity.
    """

    identity: ClientIdentity
    active_timeframe: str = DEFAULT_TIMEFRAME

    chart_data_by_timeframe: Dict[str, List[Any]] = field(default_factory=dict)
    m1_data: List[Any] = field(default_factory=list)
    timeframe_sessions: Dict[str, TradingSessionState] = field(default_factory=dict)

    ai_model: Any = None
    ai_scaler: Any = None
    ai_checkpoint: Dict[str, Any] = field(default_factory=dict)
    ai_market_candles: Any = None
    ai_error: Optional[str] = None
    ai_model_version: Optional[str] = None
    ai_scaler_version: Optional[str] = None
    ai_dataset_version: Optional[str] = None
    ai_loaded_at: Optional[float] = None
    ai_status: str = "unavailable"

    pending_setup_by_timeframe: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    startup_stage: str = "Starting"
    startup_progress: int = 0
    startup_message: str = "Starting backend..."

    # Operation source is retained for legacy backend compatibility.
    results_source: str = "testing"
    manual_analysis: ManualAnalysisState = field(default_factory=ManualAnalysisState)

    training_progress: int = 0
    training_stage: str = "idle"
    training_message: str = ""

    # UPDATE DATA lifecycle state
    update_data_status: str = field(default="idle", kw_only=True)
    update_data_result: Optional[Dict[str, Any]] = field(default=None, kw_only=True)
    update_data_request_id: Optional[str] = field(default=None, kw_only=True)

    websocket_clients: Set[Any] = field(default_factory=set)
    tasks: Dict[str, Any] = field(default_factory=dict)

    created_at: float = field(default_factory=time.time)
    last_activity_at: float = field(default_factory=time.time)

    lock: Any = field(
        default_factory=threading.RLock,
        repr=False,
        compare=False,
    )

    # These fields are keyword-only so existing positional construction remains compatible.
    testing_analysis: TestingAnalysisState = field(
        default_factory=TestingAnalysisState,
        kw_only=True,
    )
    trade_display_source: str = field(default="ai", kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ClientIdentity):
            raise TypeError("identity must be a ClientIdentity instance.")
        self.active_timeframe = normalize_timeframe(self.active_timeframe)
        if not isinstance(self.ai_checkpoint, dict):
            raise TypeError("ai_checkpoint must be a dictionary.")
        self.startup_progress = max(0, min(MAX_STARTUP_PROGRESS, int(self.startup_progress)))
        if self.testing_analysis.market is None:
            self.testing_analysis.market = self.market
        elif str(self.testing_analysis.market).strip().upper() != self.market:
            raise ValueError("Testing analysis market does not match runtime identity.")
        self.trade_display_source = self._normalize_trade_display_source(self.trade_display_source)
        self.get_session(self.active_timeframe)

    @property
    def user_id(self) -> str:
        return self.identity.user_id

    @property
    def market(self) -> str:
        return self.identity.market

    @property
    def strategy_id(self) -> str:
        return self.identity.strategy_id

    @property
    def tradingbot_id(self) -> str:
        return self.identity.tradingbot_id

    @property
    def key(self) -> Tuple[str, str, str, str]:
        return self.identity.key

    @property
    def session_id(self) -> str:
        """Return a stable non-sensitive identifier for the active runtime."""
        raw_key = "|".join((*self.identity.key, self.active_timeframe))
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:20]

    @property
    def current_session(self) -> TradingSessionState:
        """Return the state for the currently active timeframe."""
        return self.get_session(self.active_timeframe)

    @property
    def chart_data(self) -> List[Any]:
        """Compatibility alias for active timeframe chart data."""
        return self.get_chart_data()

    @chart_data.setter
    def chart_data(self, candles: Sequence[Any]) -> None:
        self.set_chart_data(candles)

    @property
    def h1_data(self) -> List[Any]:
        """Compatibility alias retained for the original H1 chart variable."""
        return self.chart_data

    @h1_data.setter
    def h1_data(self, candles: Sequence[Any]) -> None:
        self.chart_data = candles

    @property
    def pending_setup(self) -> Optional[Dict[str, Any]]:
        """Return a copy of the candidate for the active timeframe."""
        return self.get_pending_setup()

    @pending_setup.setter
    def pending_setup(self, setup: Optional[Mapping[str, Any]]) -> None:
        if setup is None:
            self.clear_pending_setup()
        else:
            self.set_pending_setup(setup)

    def touch(self) -> None:
        """Update runtime activity metadata."""
        with self.lock:
            self.last_activity_at = time.time()

    def get_session(self, timeframe: Optional[str] = None) -> TradingSessionState:
        """Get or create independent state for a normalized timeframe."""
        selected = normalize_timeframe(
            timeframe if timeframe is not None else self.active_timeframe
        )
        with self.lock:
            session = self.timeframe_sessions.get(selected)
            if session is None:
                session = TradingSessionState(
                    model_available=self.ai_model is not None and self.ai_scaler is not None,
                    model_info=copy.deepcopy(self.ai_checkpoint) if self.ai_checkpoint else {},
                )
                self.timeframe_sessions[selected] = session
            self.last_activity_at = time.time()
            return session

    def set_active_timeframe(self, timeframe: str) -> TradingSessionState:
        """Switch the active chart and trading state without losing other sessions."""
        normalized = normalize_timeframe(timeframe)
        with self.lock:
            self.active_timeframe = normalized
            self.last_activity_at = time.time()
        return self.get_session(normalized)

    def reset_active_session(
        self,
        starting_balance: float = DEFAULT_STARTING_BALANCE,
    ) -> None:
        """Reset the active timeframe session without removing market data or model."""
        with self.lock:
            self.current_session.reset(starting_balance)
            self.pending_setup_by_timeframe.pop(self.active_timeframe, None)
            self.last_activity_at = time.time()

    def set_chart_data(
        self,
        candles: Sequence[Any],
        timeframe: Optional[str] = None,
        *,
        require_chronological: bool = False,
    ) -> None:
        """Attach an independent candle list to this runtime and timeframe."""
        normalized = normalize_timeframe(
            timeframe if timeframe is not None else self.active_timeframe
        )
        prepared = _normalize_candle_sequence(
            candles,
            require_chronological=require_chronological,
        )
        with self.lock:
            self.chart_data_by_timeframe[normalized] = prepared
            if normalized == "M1":
                self.m1_data = prepared
            self.last_activity_at = time.time()

    def get_chart_data(self, timeframe: Optional[str] = None) -> List[Any]:
        """Return the current candle list for the requested timeframe."""
        normalized = normalize_timeframe(
            timeframe if timeframe is not None else self.active_timeframe
        )
        with self.lock:
            self.last_activity_at = time.time()
            return self.chart_data_by_timeframe.get(normalized, [])

    def clear_chart_data(self, timeframe: Optional[str] = None) -> None:
        """Remove one timeframe archive or all chart archives from this runtime."""
        with self.lock:
            if timeframe is None:
                self.chart_data_by_timeframe.clear()
                self.m1_data = []
            else:
                normalized = normalize_timeframe(timeframe)
                self.chart_data_by_timeframe.pop(normalized, None)
                if normalized == "M1":
                    self.m1_data = []
            self.last_activity_at = time.time()

    def set_pending_setup(
        self,
        setup: Mapping[str, Any],
        timeframe: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Store a candidate setup only within its runtime identity and timeframe."""
        payload = _copy_mapping(setup, "setup")
        _validate_identity_match(payload, self.identity)
        normalized = normalize_timeframe(
            timeframe
            or payload.get("entry_timeframe")
            or payload.get("timeframe")
            or self.active_timeframe
        )
        payload.setdefault("market", self.market)
        payload.setdefault("user_id", self.user_id)
        payload.setdefault("strategy_id", self.strategy_id)
        payload.setdefault("tradingbot_id", self.tradingbot_id)
        payload.setdefault("entry_timeframe", normalized)
        with self.lock:
            self.pending_setup_by_timeframe[normalized] = payload
            self.get_session(normalized).pending_setup = copy.deepcopy(payload)
            self.last_activity_at = time.time()
        return copy.deepcopy(payload)

    def get_pending_setup(
        self,
        timeframe: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return an isolated copy of the pending candidate for one timeframe."""
        normalized = normalize_timeframe(
            timeframe if timeframe is not None else self.active_timeframe
        )
        with self.lock:
            candidate = self.pending_setup_by_timeframe.get(normalized)
            if candidate is None:
                candidate = self.get_session(normalized).pending_setup
            self.last_activity_at = time.time()
            return copy.deepcopy(candidate) if isinstance(candidate, Mapping) else None

    def clear_pending_setup(self, timeframe: Optional[str] = None) -> None:
        """Remove the pending candidate for one timeframe or all timeframes."""
        with self.lock:
            if timeframe is None:
                self.pending_setup_by_timeframe.clear()
                for session in self.timeframe_sessions.values():
                    session.pending_setup = None
            else:
                normalized = normalize_timeframe(timeframe)
                self.pending_setup_by_timeframe.pop(normalized, None)
                self.get_session(normalized).pending_setup = None
            self.last_activity_at = time.time()

    @staticmethod
    def _normalize_trade_display_source(source: Any) -> str:
        """Normalize the chart/result selector to MANUAL or AI."""
        normalized = str(source).strip().lower()
        aliases = {
            "manual": "manual",
            "manual_trade": "manual",
            "manual_trades": "manual",
            "learning": "manual",
            "ai": "ai",
            "ai_trade": "ai",
            "ai_trades": "ai",
            "testing": "ai",
        }
        if normalized not in aliases:
            raise ValueError("trade display source must be 'manual' or 'ai'.")
        return aliases[normalized]

    def set_trade_display_source(self, source: str) -> str:
        """Switch the visible trade and result source without changing either analysis."""
        normalized = self._normalize_trade_display_source(source)
        with self.lock:
            self.trade_display_source = normalized
            self.last_activity_at = time.time()
        return normalized

    def select_testing_model(self, model_filename: str) -> str:
        """Select one model filename for this runtime's market-specific testing view."""
        with self.lock:
            selected = self.testing_analysis.select_model(model_filename, self.market)
            self.last_activity_at = time.time()
            return selected

    def start_testing_analysis(
        self,
        total_candles: int,
        *,
        model_filename: Optional[str] = None,
        model_version: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> None:
        """Start AI chart testing without resetting MANUAL analysis or trade state."""
        with self.lock:
            self.testing_analysis.start(
                total_candles=total_candles,
                model_filename=model_filename,
                market=self.market,
                model_version=model_version,
                run_id=run_id,
            )
            self.last_activity_at = time.time()

    def update_testing_progress(
        self,
        current_index: int,
        total_candles: Optional[int] = None,
        *,
        message: Optional[str] = None,
    ) -> int:
        """Update AI progress according to the chart position, independent of trade count."""
        with self.lock:
            progress = self.testing_analysis.update_progress(
                current_index=current_index,
                total_candles=(
                    total_candles
                    if total_candles is not None
                    else self.testing_analysis.total_candles
                ),
                message=message,
            )
            self.last_activity_at = time.time()
            return progress

    def record_ai_testing_trade(self, trade: Mapping[str, Any]) -> Dict[str, Any]:
        """Store one AI testing trade separately from the active manual session."""
        _validate_identity_match(trade, self.identity)
        with self.lock:
            payload = self.testing_analysis.record_trade(trade)
            self.last_activity_at = time.time()
            return payload

    def complete_testing_analysis(
        self,
        results: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Commit completed AI results without modifying MANUAL analysis results."""
        with self.lock:
            payload = self.testing_analysis.complete(results)
            self.last_activity_at = time.time()
            return payload

    def fail_testing_analysis(self, error: Any) -> None:
        """Mark the AI backtest as failed while keeping its last completed results."""
        with self.lock:
            self.testing_analysis.fail(error)
            self.last_activity_at = time.time()

    def pause_testing_analysis(self, message: str = "AI backtest paused.") -> None:
        """Pause the active AI backtest without changing MANUAL analysis."""
        with self.lock:
            self.testing_analysis.pause(message)
            self.last_activity_at = time.time()

    def reset_testing_analysis(
        self,
        *,
        preserve_results: bool = True,
        preserve_selection: bool = True,
    ) -> None:
        """Reset AI testing lifecycle state without resetting MANUAL analysis."""
        with self.lock:
            self.testing_analysis.reset(
                preserve_results=preserve_results,
                preserve_selection=preserve_selection,
            )
            self.last_activity_at = time.time()

    def get_visible_analysis_results(self) -> Dict[str, Any]:
        """Return a copy of the result set selected by the chart trade display switch."""
        with self.lock:
            if self.trade_display_source == "manual":
                return copy.deepcopy(self.manual_analysis.results)
            return copy.deepcopy(self.testing_analysis.results)

    def set_ai_artifacts(
        self,
        model: Any,
        scaler: Any,
        checkpoint: Mapping[str, Any],
        market_candles: Any,
        *,
        model_version: Optional[str] = None,
        scaler_version: Optional[str] = None,
        dataset_version: Optional[str] = None,
    ) -> None:
        """Attach a complete model bundle after its caller verifies integrity."""
        if model is None or scaler is None:
            raise ValueError("Both model and scaler are required.")
        checkpoint_payload = _copy_mapping(checkpoint, "checkpoint")
        if not isinstance(market_candles, Mapping) or not market_candles:
            raise ValueError("market_candles must be a non-empty timeframe mapping.")
        with self.lock:
            self.ai_model = model
            self.ai_scaler = scaler
            self.ai_checkpoint = checkpoint_payload
            self.ai_market_candles = market_candles
            self.ai_model_version = model_version or checkpoint_payload.get("model_version")
            self.ai_scaler_version = scaler_version or checkpoint_payload.get("scaler_version")
            self.ai_dataset_version = dataset_version or checkpoint_payload.get("dataset_version")
            self.ai_loaded_at = time.time()
            self.ai_error = None
            self.ai_status = "loaded"
            for session in self.timeframe_sessions.values():
                session.model_available = True
                session.model_info = copy.deepcopy(checkpoint_payload)
            self.last_activity_at = time.time()

    def clear_ai_artifacts(self, error: Optional[str] = None) -> None:
        """Clear model objects and metadata after load failure or identity change."""
        with self.lock:
            self.ai_model = None
            self.ai_scaler = None
            self.ai_checkpoint = {}
            self.ai_market_candles = None
            self.ai_model_version = None
            self.ai_scaler_version = None
            self.ai_dataset_version = None
            self.ai_loaded_at = None
            self.ai_error = str(error) if error else None
            self.ai_status = "error" if error else "unavailable"
            for session in self.timeframe_sessions.values():
                session.model_available = False
                session.model_info = {}
                session.last_model_signal = None
            self.last_activity_at = time.time()

    def set_startup_progress(
        self,
        stage: str,
        progress: int,
        message: str,
    ) -> None:
        """Set a bounded startup status for the frontend."""
        with self.lock:
            self.startup_stage = str(stage)
            self.startup_progress = max(0, min(MAX_STARTUP_PROGRESS, int(progress)))
            self.startup_message = str(message)
            self.last_activity_at = time.time()

    def set_training_progress(
        self,
        progress: int,
        *,
        stage: Optional[str] = None,
        message: Optional[str] = None,
    ) -> None:
        """Update bounded training progress for this TradingBot."""
        with self.lock:
            self.training_progress = max(
                0,
                min(MAX_STARTUP_PROGRESS, int(progress)),
            )

            if stage is not None:
                self.training_stage = str(stage)

            if message is not None:
                self.training_message = str(message)

            self.last_activity_at = time.time()

    def set_update_data_state(
        self,
        status: str,
        *,
        request_id: Optional[str] = None,
        result: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Store the UPDATE DATA lifecycle state for this runtime."""

        normalized_status = str(status).strip().lower()

        allowed_statuses = {
            "idle",
            "running",
            "completed",
            "failed",
        }

        if normalized_status not in allowed_statuses:
            raise ValueError(
                f"Invalid update data status: {normalized_status}"
            )

        normalized_request_id = (
            str(request_id).strip()
            if request_id is not None
            else None
        )

        if not normalized_request_id:
            normalized_request_id = None

        result_payload = (
            _copy_mapping(result, "update_data_result")
            if result is not None
            else None
        )

        with self.lock:
            self.update_data_status = normalized_status
            self.update_data_request_id = normalized_request_id
            self.update_data_result = result_payload
            self.last_activity_at = time.time()

    def set_task(self, task_name: str, task: Any) -> None:
        """Register or remove one named asynchronous task."""
        name = str(task_name).strip()
        if not name:
            raise ValueError("task_name must not be empty.")
        with self.lock:
            if task is None:
                self.tasks.pop(name, None)
            else:
                self.tasks[name] = task
            self.last_activity_at = time.time()

    def register_task(self, task_name: str, task: Any) -> bool:
        """Register a task only if the name is not already occupied."""
        name = str(task_name).strip()
        if not name:
            raise ValueError("task_name must not be empty.")
        if task is None:
            raise ValueError("task must not be None.")
        with self.lock:
            current = self.tasks.get(name)
            if current is not None:
                done_method = getattr(current, "done", None)
                if not callable(done_method) or not done_method():
                    return False
            self.tasks[name] = task
            self.last_activity_at = time.time()
            return True

    def get_task(self, task_name: str) -> Any:
        """Return a registered task or None."""
        with self.lock:
            return self.tasks.get(str(task_name).strip())

    def clear_task(self, task_name: str, expected_task: Any = None) -> None:
        """Clear a named task, optionally only if it is the expected instance."""
        name = str(task_name).strip()
        with self.lock:
            current = self.tasks.get(name)
            if current is None:
                return
            if expected_task is not None and current is not expected_task:
                return
            self.tasks.pop(name, None)
            self.last_activity_at = time.time()

    def add_websocket_client(self, websocket: Any) -> None:
        """Register a connected WebSocket client for this runtime."""
        with self.lock:
            self.websocket_clients.add(websocket)
            self.last_activity_at = time.time()

    def remove_websocket_client(self, websocket: Any) -> None:
        """Remove a disconnected WebSocket client."""
        with self.lock:
            self.websocket_clients.discard(websocket)
            self.last_activity_at = time.time()

    def get_websocket_clients(self) -> List[Any]:
        """Return a snapshot of connected WebSocket clients."""
        with self.lock:
            return list(self.websocket_clients)

    def as_dict(self) -> Dict[str, Any]:
        """Return frontend-safe runtime metadata without live model or task objects."""
        with self.lock:
            session = self.current_session
            return {
                "identity": self.identity.as_dict(),
                "market": self.market,
                "timeframe": self.active_timeframe,
                "session_id": self.session_id,
                "running": session.running,
                "trading_enabled": session.trading_enabled,
                "analysis_status": session.analysis_status,
                "analysis_phase": session.analysis_phase,
                "model_available": session.model_available,
                "model_status": self.ai_status,
                "model_version": self.ai_model_version,
                "scaler_version": self.ai_scaler_version,
                "dataset_version": self.ai_dataset_version,
                "startup_stage": self.startup_stage,
                "startup_progress": self.startup_progress,
                "startup_message": self.startup_message,
                "training_progress": self.training_progress,
                "training_stage": self.training_stage,
                "training_message": self.training_message,
                "update_data_status": self.update_data_status,
                "update_data_result": copy.deepcopy(self.update_data_result),
                "update_data_request_id": self.update_data_request_id,
                "connected_clients": len(self.websocket_clients),
                "active_tasks": sorted(self.tasks),
                "candles_loaded": len(self.get_chart_data()),
                "pending_setup": self.get_pending_setup() is not None,
                "results_source": self.results_source,
                "trade_display_source": self.trade_display_source,
                "manual_analysis": self.manual_analysis.as_dict(),
                "manual_analysis_results": copy.deepcopy(self.manual_analysis.results),
                **self.testing_analysis.as_dict(),
                "created_at": self.created_at,
                "last_activity_at": self.last_activity_at,
            }


# ============================================================================
# RUNTIME REGISTRY
# ============================================================================

class RuntimeRegistry:
    """Thread-safe registry containing one runtime per complete TradingBot identity."""

    def __init__(self) -> None:
        self._runtimes: Dict[Tuple[str, str, str, str], RuntimeContext] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _validate_identity(identity: ClientIdentity) -> Tuple[str, str, str, str]:
        if not isinstance(identity, ClientIdentity):
            raise TypeError("identity must be a ClientIdentity instance.")
        key = identity.key
        if not isinstance(key, tuple) or len(key) != 4:
            raise ValueError("ClientIdentity.key must contain four identity fields.")
        normalized = tuple(str(value).strip() for value in key)
        if any(not value for value in normalized):
            raise ValueError("Every ClientIdentity field must be non-empty.")
        return cast(Tuple[str, str, str, str], normalized)

    def get_or_create(
        self,
        identity: ClientIdentity,
        timeframe: str = DEFAULT_TIMEFRAME,
    ) -> RuntimeContext:
        """Return the existing runtime or create one for this exact identity."""
        key = self._validate_identity(identity)
        normalized_timeframe = normalize_timeframe(timeframe)
        with self._lock:
            runtime = self._runtimes.get(key)
            if runtime is None:
                runtime = RuntimeContext(
                    identity=identity,
                    active_timeframe=normalized_timeframe,
                )
                self._runtimes[key] = runtime
            else:
                runtime.touch()
            return runtime

    def get(self, identity: ClientIdentity) -> Optional[RuntimeContext]:
        """Return an existing runtime without creating one."""
        key = self._validate_identity(identity)
        with self._lock:
            runtime = self._runtimes.get(key)
            if runtime is not None:
                runtime.touch()
            return runtime

    def remove(self, identity: ClientIdentity) -> Optional[RuntimeContext]:
        """Remove and return one runtime without implicitly cancelling its tasks."""
        key = self._validate_identity(identity)
        with self._lock:
            return self._runtimes.pop(key, None)

    def list_runtimes(self, user_id: Optional[str] = None) -> List[RuntimeContext]:
        """Return registered runtimes, optionally restricted to one customer."""
        with self._lock:
            runtimes = list(self._runtimes.values())
        if user_id is None:
            return runtimes
        normalized_user_id = str(user_id).strip()
        return [runtime for runtime in runtimes if runtime.user_id == normalized_user_id]

    def get_by_key(
        self,
        key: Tuple[str, str, str, str],
    ) -> Optional[RuntimeContext]:
        """Return a runtime by its four-part identity tuple."""
        if not isinstance(key, tuple) or len(key) != 4:
            raise ValueError("Runtime key must contain four identity fields.")
        normalized = tuple(str(value).strip() for value in key)
        if any(not value for value in normalized):
            raise ValueError("Runtime key fields must be non-empty.")
        with self._lock:
            return self._runtimes.get(normalized)

    def clear(self) -> None:
        """Remove all runtime references without cancelling their tasks."""
        with self._lock:
            self._runtimes.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._runtimes)


# ============================================================================
# ASYNC TASK CLEANUP
# ============================================================================

async def cancel_runtime_tasks(runtime: RuntimeContext) -> None:
    """Cancel and await all active asyncio tasks registered for one TradingBot."""
    if not isinstance(runtime, RuntimeContext):
        raise TypeError("runtime must be a RuntimeContext instance.")

    with runtime.lock:
        task_items = list(runtime.tasks.items())

    unique_tasks: List[Any] = []
    seen_ids: Set[int] = set()
    for _, task in task_items:
        if task is None or id(task) in seen_ids:
            continue
        seen_ids.add(id(task))
        done_method = getattr(task, "done", None)
        cancel_method = getattr(task, "cancel", None)
        if callable(cancel_method) and (not callable(done_method) or not done_method()):
            unique_tasks.append(task)

    for task in unique_tasks:
        try:
            task.cancel()
        except Exception:
            continue

    awaitables = [task for task in unique_tasks if asyncio.isfuture(task) or asyncio.iscoroutine(task)]
    if awaitables:
        await asyncio.gather(*awaitables, return_exceptions=True)

    with runtime.lock:
        for name, task in task_items:
            current = runtime.tasks.get(name)
            if current is task:
                runtime.tasks.pop(name, None)
        for session in runtime.timeframe_sessions.values():
            session.running = False
            if session.analysis_status == "running":
                session.pause_if_running()
        if any(name in {"testing", "ai_testing", "testing_analysis"} for name, _ in task_items):
            runtime.testing_analysis.pause("AI backtest was cancelled.")
        runtime.last_activity_at = time.time()


# ============================================================================
# DEFAULT REGISTRY AND HELPERS
# ============================================================================

RUNTIME_REGISTRY = RuntimeRegistry()


def get_runtime(
    identity: ClientIdentity,
    timeframe: str = DEFAULT_TIMEFRAME,
) -> RuntimeContext:
    """Get or create the default runtime for one TradingBot identity."""
    return RUNTIME_REGISTRY.get_or_create(identity, timeframe)


def find_runtime(identity: ClientIdentity) -> Optional[RuntimeContext]:
    """Find one runtime without creating it."""
    return RUNTIME_REGISTRY.get(identity)


def remove_runtime(identity: ClientIdentity) -> Optional[RuntimeContext]:
    """Remove one runtime from the default registry."""
    return RUNTIME_REGISTRY.remove(identity)


def list_runtimes(user_id: Optional[str] = None) -> List[RuntimeContext]:
    """List all default runtimes or only those belonging to one customer."""
    return RUNTIME_REGISTRY.list_runtimes(user_id)


# ============================================================================
# EXPORTS
# ============================================================================

__all__ = [
    "DEFAULT_TIMEFRAME",
    "DEFAULT_STARTING_BALANCE",
    "DEFAULT_LAST_MODEL_ENTRY_INDEX",
    "TradingSessionState",
    "ManualAnalysisState",
    "TestingAnalysisState",
    "RuntimeContext",
    "RuntimeRegistry",
    "RUNTIME_REGISTRY",
    "get_runtime",
    "find_runtime",
    "remove_runtime",
    "list_runtimes",
    "cancel_runtime_tasks",
]
