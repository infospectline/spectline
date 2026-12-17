"""Central configuration for the Spectline AI engine."""

from __future__ import annotations

# ============================================================================
# IMPORTS
# ============================================================================

import random
import re
from pathlib import Path
from typing import Final

import numpy as np
import torch

try:
    from client import (
        BASE_DIR as CLIENT_BASE_DIR,
        CHARTS_ROOT as CLIENT_CHARTS_ROOT,
        DATA_ROOT as CLIENT_DATA_ROOT,
        TRADING_SETUP_ROOT as CLIENT_TRADING_SETUP_ROOT,
        DEFAULT_CANDLE_FILENAME,
        DEFAULT_MODEL_FILENAME,
        DEFAULT_SETUP_FILENAME,
        WEB_MODE as CLIENT_WEB_MODE,
        SUPPORTED_TIMEFRAMES as CLIENT_SUPPORTED_TIMEFRAMES,
        ClientIdentity,
        get_client_paths,
    )
except ImportError:
    from ..client import (
        BASE_DIR as CLIENT_BASE_DIR,
        CHARTS_ROOT as CLIENT_CHARTS_ROOT,
        DATA_ROOT as CLIENT_DATA_ROOT,
        TRADING_SETUP_ROOT as CLIENT_TRADING_SETUP_ROOT,
        DEFAULT_CANDLE_FILENAME,
        DEFAULT_MODEL_FILENAME,
        DEFAULT_SETUP_FILENAME,
        WEB_MODE as CLIENT_WEB_MODE,
        SUPPORTED_TIMEFRAMES as CLIENT_SUPPORTED_TIMEFRAMES,
        ClientIdentity,
        get_client_paths,
    )


# ============================================================================
# PROJECT PATHS
# ============================================================================

BASE_DIR: Final[Path] = Path(CLIENT_BASE_DIR).resolve()

ENGINE_ROOT: Final[Path] = BASE_DIR / "engine"

WEB_MODE: Final[bool] = bool(CLIENT_WEB_MODE)

TRADING_SETUP_ROOT: Final[Path] = (
    Path(CLIENT_TRADING_SETUP_ROOT).expanduser().resolve()
)

CHARTS_ROOT: Final[Path] = (
    Path(CLIENT_CHARTS_ROOT).expanduser().resolve()
)


# ============================================================================
# CUSTOMER AND MODEL STORAGE ROOTS
# ============================================================================


USER_DATA_ROOT: Final[Path | None] = (
    Path(CLIENT_DATA_ROOT).expanduser().resolve()
    if WEB_MODE
    else None
)

CUSTOMERS_ROOT: Final[Path | None] = USER_DATA_ROOT



LOCAL_MODELS_ROOT: Final[Path | None] = (
    BASE_DIR / "MODELS"
    if not WEB_MODE
    else None
)

MODELS_ROOT: Final[Path | None] = LOCAL_MODELS_ROOT


# ============================================================================
# MARKET MEMORY STORAGE
# ============================================================================

MARKET_MEMORY_ROOT: Final[Path] = BASE_DIR / "MARKET_MEMORY"

MARKET_PATTERN_ROOT: Final[Path] = (
    MARKET_MEMORY_ROOT / "PATTERNS"
)

MARKET_EVENT_ROOT: Final[Path] = (
    MARKET_MEMORY_ROOT / "EVENTS"
)

PATTERN_CATALOG_ROOT: Final[Path] = (
    MARKET_MEMORY_ROOT / "CATALOGS"
)


# ============================================================================
# MODEL AND FILE CONFIGURATION
# ============================================================================

SETUP_FILENAME: Final[str] = DEFAULT_SETUP_FILENAME

CANDLE_FILENAME: Final[str] = DEFAULT_CANDLE_FILENAME

MODEL_FILENAME: Final[str] = DEFAULT_MODEL_FILENAME

MODEL_FILE_EXTENSION: Final[str] = ".pth"

MODEL_RUNTIME_DIRECTORY_NAME: Final[str] = "RUNTIME"

CUSTOMER_MODELS_DIRECTORY_NAME: Final[str] = "MODELS"

CUSTOMER_RESULTS_DIRECTORY_NAME: Final[str] = "RUNTIME"

CUSTOMER_RUNTIME_DIRECTORY_NAME: Final[str] = "RUNTIME"

CUSTOMER_TIMELINE_DIRECTORY_NAME: Final[str] = "TIMELINE"


# ============================================================================
# IDENTITY-BASED MODEL PATH RESOLUTION
# ============================================================================

def models_root_for(identity: ClientIdentity) -> Path:
    """
    Return the exact MODELS/<MARKET> directory
    for the specified customer and market.

    All paths are resolved through client.py.
    """

    paths = get_client_paths(identity)

    return Path(
        paths.models_root
    ).expanduser().resolve()


def runtime_root_for(identity: ClientIdentity) -> Path:
    """
    Return the exact MODELS/<MARKET>/RUNTIME directory
    for the specified customer and market.

    All paths are resolved through client.py.
    """

    paths = get_client_paths(identity)

    return Path(
        paths.runtime_root
    ).expanduser().resolve()


# ============================================================================
# IDENTITY AND DATA SCOPE
# ============================================================================

CUSTOMER_IDENTITY_FIELDS: Final[tuple[str, ...]] = (
    "user_id",
    "market",
    "strategy_id",
    "tradingbot_id",
)

CUSTOMER_EXPERIENCE_SCOPE_FIELDS: Final[tuple[str, ...]] = (
    "user_id",
    "market",
    "strategy_id",
    "tradingbot_id",
)

MARKET_PATTERN_SCOPE_FIELDS: Final[tuple[str, ...]] = (
    "market",
    "timeframe",
)


# ============================================================================
# TIME AND CHRONOLOGY CONFIGURATION
# ============================================================================

TIMESTAMP_UNIT: Final[str] = "unix_seconds"
TIMESTAMP_TIMEZONE: Final[str] = "UTC"
CANDLE_TIMESTAMP_REFERENCE: Final[str] = "OPEN"
HISTORY_PROCESSING_ORDER: Final[str] = "ASCENDING"
HISTORY_STAGE_YEARS: Final[int] = 5

REQUIRE_CLOSED_CANDLES: Final[bool] = True
REQUIRE_POINT_IN_TIME_FEATURES: Final[bool] = True
REQUIRE_PATTERN_RECOGNITION_TIME: Final[bool] = True
EXCLUDE_FUTURE_EVENTS_FROM_PREDICTION: Final[bool] = True


# ============================================================================
# TIMEFRAME CONFIGURATION
# ============================================================================

ALL_TIMEFRAMES: Final[tuple[str, ...]] = (
    "M1",
    "M5",
    "M15",
    "M30",
    "H1",
    "H4",
    "D1",
    "W1",
)

WEB_MODE_TIMEFRAMES: Final[tuple[str, ...]] = (
    "M15",
    "M30",
    "H1",
    "H4",
    "D1",
    "W1",
)

LOCAL_TIMEFRAMES: Final[tuple[str, ...]] = ALL_TIMEFRAMES

SUPPORTED_TIMEFRAMES: Final[tuple[str, ...]] = (
    WEB_MODE_TIMEFRAMES if WEB_MODE else LOCAL_TIMEFRAMES
)

ALL_TIMEFRAME_SET: Final[frozenset[str]] = frozenset(ALL_TIMEFRAMES)
SUPPORTED_TIMEFRAME_SET: Final[frozenset[str]] = frozenset(
    SUPPORTED_TIMEFRAMES
)

ALL_TIMEFRAME_TO_INDEX: Final[dict[str, int]] = {
    timeframe: index
    for index, timeframe in enumerate(ALL_TIMEFRAMES)
}

TIMEFRAME_TO_INDEX: Final[dict[str, int]] = {
    timeframe: index
    for index, timeframe in enumerate(SUPPORTED_TIMEFRAMES)
}

TIMEFRAME_INDEX_TO_NAME: Final[dict[int, str]] = {
    index: timeframe
    for timeframe, index in TIMEFRAME_TO_INDEX.items()
}

TIMEFRAME_SECONDS: Final[dict[str, int]] = {
    "M1": 60,
    "M5": 5 * 60,
    "M15": 15 * 60,
    "M30": 30 * 60,
    "H1": 60 * 60,
    "H4": 4 * 60 * 60,
    "D1": 24 * 60 * 60,
    "W1": 7 * 24 * 60 * 60,
}

LOOKBACK_BY_TIMEFRAME: Final[dict[str, int]] = {
    "M1": 32,
    "M5": 32,
    "M15": 32,
    "M30": 24,
    "H1": 24,
    "H4": 20,
    "D1": 16,
    "W1": 12,
}

RESOLUTION_TIMEFRAME_PRIORITY: Final[tuple[str, ...]] = (
    "M1",
    "M5",
    "M15",
    "M30",
    "H1",
    "H4",
    "D1",
    "W1",
)


# ============================================================================
# PATTERN CATALOG CONFIGURATION
# ============================================================================

PATTERN_ID_DIGITS: Final[int] = 4
PATTERN_ID_STORAGE_TYPE: Final[str] = "string"
PATTERN_ID_ENCODING: Final[str] = "categorical"
PATTERN_CATEGORY_CODE_SUFFIX: Final[str] = "000"
PATTERN_ID_VALIDATION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[0-9]{4}$"
)

PATTERN_CATEGORY_ID_TO_NAME: Final[dict[int, str]] = {
    0: "LEVELS",
    1: "TRENDLINES_TREND_CHANNELS",
    2: "PARALLEL_PATTERNS",
    3: "TRIANGLES_WEDGES",
    4: "PENNANTS",
    5: "MULTI_PIVOT_PATTERNS",
    6: "COMPLEX_STRUCTURAL_PATTERNS",
    7: "CANDLESTICK_PATTERNS",
    8: "WAVE_PATTERNS",
    9: "HARMONIC_PATTERNS",
}

PATTERN_CATEGORY_NAME_TO_ID: Final[dict[str, int]] = {
    name: category_id
    for category_id, name in PATTERN_CATEGORY_ID_TO_NAME.items()
}

MARKET_EVENT_TYPES: Final[tuple[str, ...]] = (
    "BREAKOUT",
    "FALSE_BREAKOUT",
    "RETEST",
    "REJECTION",
    "LIQUIDITY_SWEEP",
)


# ============================================================================
# TRADE OUTCOME AND PROBABILITY CONFIGURATION
# ============================================================================

OUTCOME_SL_FIRST: Final[int] = 0
OUTCOME_TP_FIRST: Final[int] = 1

TRADE_OUTCOME_TO_LABEL: Final[dict[str, int]] = {
    "SL_FIRST": OUTCOME_SL_FIRST,
    "TP_FIRST": OUTCOME_TP_FIRST,
}

LABEL_TO_TRADE_OUTCOME: Final[dict[int, str]] = {
    label: outcome
    for outcome, label in TRADE_OUTCOME_TO_LABEL.items()
}

PROBABILITY_TARGET_NAME: Final[str] = "TP_BEFORE_SL"
PROBABILITY_MIN_VALUE: Final[float] = 0.0
PROBABILITY_MAX_VALUE: Final[float] = 1.0
PROBABILITY_PERCENT_MULTIPLIER: Final[float] = 100.0

PREDICTION_TIME_FIELD: Final[str] = "predicted_at"
PREDICTED_PROBABILITY_FIELD: Final[str] = "predicted_probability_at_entry"
ACTUAL_OUTCOME_FIELD: Final[str] = "actual_outcome"
OUTCOME_KNOWN_AT_FIELD: Final[str] = "outcome_known_at"

EXCLUDE_OPEN_TRADES_FROM_FINAL_RESULTS: Final[bool] = True
EXCLUDE_AMBIGUOUS_TRADES_FROM_BINARY_LABELS: Final[bool] = True


# ============================================================================
# RANDOMNESS AND TRAINING DEFAULTS
# ============================================================================

SEED: Final[int] = 42

DEFAULT_EPOCHS: Final[int] = 80
DEFAULT_BATCH_SIZE: Final[int] = 64
DEFAULT_LEARNING_RATE: Final[float] = 1e-3
DEFAULT_WEIGHT_DECAY: Final[float] = 1e-5

HARD_NEGATIVE_OFFSETS: Final[tuple[int, ...]] = (
    -12,
    -8,
    -5,
    -3,
    -2,
    -1,
    1,
    2,
    3,
    5,
    8,
    12,
)

RANDOM_NEGATIVE_MULTIPLIER: Final[int] = 2
POSITIVE_EXCLUSION_SECONDS: Final[int] = 30 * 60


# ============================================================================
# MARKET DIRECTION INDEXES
# ============================================================================

DIRECTION_TO_INDEX: Final[dict[str, int]] = {
    "WAIT": 0,
    "LONG": 1,
    "SHORT": 2,
}


# ============================================================================
# REPRODUCIBILITY
# ============================================================================

def set_seed(seed: int = SEED) -> None:
    """Set random seeds for Python, NumPy and PyTorch."""
    resolved_seed = int(seed)
    random.seed(resolved_seed)
    np.random.seed(resolved_seed)
    torch.manual_seed(resolved_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(resolved_seed)


# ============================================================================
# TIMEFRAME HELPERS
# ============================================================================

def normalize_known_timeframe(timeframe: str) -> str:
    """Normalize a timeframe supported by the complete Spectline catalog."""
    normalized = str(timeframe).strip().upper()

    if normalized not in ALL_TIMEFRAME_SET:
        raise ValueError(f"Unknown timeframe: {normalized}.")

    return normalized


def normalize_timeframe(timeframe: str) -> str:
    """Normalize a timeframe and validate it for the current runtime mode."""
    normalized = normalize_known_timeframe(timeframe)

    if normalized not in SUPPORTED_TIMEFRAME_SET:
        mode = "WebMode" if WEB_MODE else "local mode"
        raise ValueError(
            f"Timeframe '{normalized}' is not supported in {mode}."
        )

    return normalized


def timeframe_seconds(timeframe: str) -> int:
    """Return the duration in seconds for a runtime-supported timeframe."""
    normalized = normalize_timeframe(timeframe)
    return TIMEFRAME_SECONDS[normalized]


def known_timeframe_seconds(timeframe: str) -> int:
    """Return the duration in seconds for any configured timeframe."""
    normalized = normalize_known_timeframe(timeframe)
    return TIMEFRAME_SECONDS[normalized]


def timeframe_lookback(timeframe: str) -> int:
    """Return the configured feature lookback for a runtime-supported timeframe."""
    normalized = normalize_timeframe(timeframe)
    return LOOKBACK_BY_TIMEFRAME[normalized]


def available_timeframes(timeframes: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Return requested timeframes available in the current runtime mode."""
    requested = {normalize_known_timeframe(item) for item in timeframes}
    return tuple(
        timeframe
        for timeframe in SUPPORTED_TIMEFRAMES
        if timeframe in requested
    )


# ============================================================================
# CONFIGURATION VALIDATION
# ============================================================================

def validate_configuration() -> None:
    """Validate shared configuration values and cross-module assumptions."""
    if len(ALL_TIMEFRAMES) != len(ALL_TIMEFRAME_SET):
        raise RuntimeError("The complete timeframe configuration has duplicates.")

    if set(ALL_TIMEFRAMES) != set(CLIENT_SUPPORTED_TIMEFRAMES):
        raise RuntimeError(
            "The AI timeframe configuration does not match client.py. "
            "Update both timeframe definitions together."
        )

    if not set(WEB_MODE_TIMEFRAMES).issubset(ALL_TIMEFRAME_SET):
        raise RuntimeError("WebMode contains an unknown timeframe.")

    if set(SUPPORTED_TIMEFRAMES) - set(TIMEFRAME_SECONDS):
        raise RuntimeError("A supported timeframe has no duration configured.")

    if set(SUPPORTED_TIMEFRAMES) - set(LOOKBACK_BY_TIMEFRAME):
        raise RuntimeError("A supported timeframe has no lookback configured.")

    if any(value <= 0 for value in TIMEFRAME_SECONDS.values()):
        raise RuntimeError("Timeframe durations must be positive.")

    if any(value <= 0 for value in LOOKBACK_BY_TIMEFRAME.values()):
        raise RuntimeError("Timeframe lookbacks must be positive.")

    if HISTORY_STAGE_YEARS <= 0:
        raise RuntimeError("History stage duration must be positive.")

    if PATTERN_ID_DIGITS != 4 or len(PATTERN_CATEGORY_ID_TO_NAME) != 10:
        raise RuntimeError("The pattern catalog configuration is invalid.")

    if set(PATTERN_CATEGORY_ID_TO_NAME) != set(range(10)):
        raise RuntimeError("Pattern category IDs must cover digits zero to nine.")

    if TRADE_OUTCOME_TO_LABEL != {"SL_FIRST": 0, "TP_FIRST": 1}:
        raise RuntimeError("Trade outcome labels must remain SL_FIRST=0 and TP_FIRST=1.")


validate_configuration()

# ============================================================================
# AUTONOMOUS MODEL CONFIGURATION
# ============================================================================

MODEL_FORMAT_VERSION: Final[int] = 7
MODEL_ARCHITECTURE_VERSION: Final[int] = MODEL_FORMAT_VERSION
MODEL_TARGET_SCHEMA: Final[str] = "AUTONOMOUS_ACTION_ENTRY_SL_TP_V2"
DATASET_TARGET_NAME: Final[str] = MODEL_TARGET_SCHEMA

ACTION_CLASSES: Final[tuple[str, ...]] = ("BUY", "SELL")
ACTION_TO_INDEX: Final[dict[str, int]] = {
    action: index for index, action in enumerate(ACTION_CLASSES)
}
INDEX_TO_ACTION: Final[dict[int, str]] = {
    index: action for action, index in ACTION_TO_INDEX.items()
}

DIRECTION_TO_ACTION: Final[dict[str, str]] = {
    "LONG": "BUY",
    "SHORT": "SELL",
}

PRICE_TARGET_FIELDS: Final[tuple[str, ...]] = (
    "entry",
    "stop_loss",
    "take_profit",
)
PRICE_TARGET_UNITS: Final[str] = "ATR_OFFSETS_FROM_LAST_CLOSED_CLOSE"
PRICE_PARAMETERIZATION: Final[str] = "ENTRY_OFFSET_AND_POSITIVE_SL_TP_DISTANCES_ATR"
OUTCOME_TARGET_NAME: Final[str] = "TP_BEFORE_SL_AUXILIARY"
MODEL_OUTPUT_HEADS: Final[tuple[str, ...]] = (
    "action_head",
    "price_head",
    "outcome_head",
)

AUTONOMOUS_ACTIONS: Final[tuple[str, ...]] = ACTION_CLASSES
AUTONOMOUS_ACTION_TO_INDEX: Final[dict[str, int]] = ACTION_TO_INDEX
AUTONOMOUS_INDEX_TO_ACTION: Final[dict[int, str]] = INDEX_TO_ACTION
AUTONOMOUS_PRICE_FIELDS: Final[tuple[str, ...]] = PRICE_TARGET_FIELDS
AUTONOMOUS_PRICE_TARGET_UNITS: Final[str] = PRICE_TARGET_UNITS
AUTONOMOUS_OUTCOME_UNKNOWN: Final[int] = -1

AUTONOMOUS_DATASET_SCHEMA_VERSION: Final[int] = 5
AUTONOMOUS_LABEL_SCHEMA_VERSION: Final[int] = 1
MARKET_FEATURE_SCHEMA_VERSION: Final[int] = 1
PRICE_ACTION_SCHEMA_VERSION: Final[int] = 1
SCALING_SCHEMA_VERSION: Final[int] = 3

COMBINED_MARKET_FEATURE_SCHEMA_KIND: Final[str] = "MARKET_PRICE_ACTION_POINT_IN_TIME"
COMBINED_MARKET_FEATURE_SCHEMA_VERSION: Final[int] = 2
AUTONOMOUS_FEATURE_SCHEMA_KIND: Final[str] = COMBINED_MARKET_FEATURE_SCHEMA_KIND
AUTONOMOUS_FEATURE_SCHEMA_VERSION: Final[int] = COMBINED_MARKET_FEATURE_SCHEMA_VERSION

MARKET_FEATURES_PER_TIMEFRAME: Final[int] = 20
CALENDAR_FEATURE_COUNT: Final[int] = 4
PRICE_ACTION_FEATURES_PER_TIMEFRAME: Final[int] = 62
PRICE_ACTION_VALIDITY_MASKS_PER_FEATURE: Final[int] = 1
MODEL_INPUT_TIMEFRAME_ORDER: Final[tuple[str, ...]] = SUPPORTED_TIMEFRAMES

MARKET_STATE_FEATURE_COUNT: Final[int] = (
    len(MODEL_INPUT_TIMEFRAME_ORDER) * MARKET_FEATURES_PER_TIMEFRAME
    + CALENDAR_FEATURE_COUNT
)
PRICE_ACTION_STATE_FEATURE_COUNT: Final[int] = (
    len(MODEL_INPUT_TIMEFRAME_ORDER)
    * PRICE_ACTION_FEATURES_PER_TIMEFRAME
    * (1 + PRICE_ACTION_VALIDITY_MASKS_PER_FEATURE)
)
MODEL_INPUT_FEATURE_COUNT: Final[int] = (
    MARKET_STATE_FEATURE_COUNT + PRICE_ACTION_STATE_FEATURE_COUNT
)
AUTONOMOUS_FEATURE_COUNT: Final[int] = MODEL_INPUT_FEATURE_COUNT
MODEL_FEATURE_SCHEMA_NAME: Final[str] = COMBINED_MARKET_FEATURE_SCHEMA_KIND
MODEL_FEATURE_SCHEMA_VERSION: Final[int] = COMBINED_MARKET_FEATURE_SCHEMA_VERSION
MODEL_FEATURE_DTYPE: Final[str] = "float32"

DEFAULT_ACTION_CONFIDENCE_THRESHOLD: Final[float] = 0.60
DEFAULT_CLASSIFICATION_THRESHOLD: Final[float] = DEFAULT_ACTION_CONFIDENCE_THRESHOLD
MIN_PRICE_DISTANCE_ATR: Final[float] = 1e-4


# ============================================================================
# AUTONOMOUS TRAINING CONFIGURATION
# ============================================================================

DEFAULT_HIDDEN_SIZES: Final[tuple[int, ...]] = (256, 128, 64)
DEFAULT_DROPOUT_1: Final[float] = 0.10
DEFAULT_DROPOUT_2: Final[float] = 0.08
DEFAULT_ACTION_LOSS_WEIGHT: Final[float] = 1.0
DEFAULT_PRICE_LOSS_WEIGHT: Final[float] = 1.0
DEFAULT_OUTCOME_LOSS_WEIGHT: Final[float] = 0.15
DEFAULT_EARLY_STOPPING_PATIENCE: Final[int] = 12
DEFAULT_MIN_DELTA: Final[float] = 1e-4
DEFAULT_MAX_GRADIENT_NORM: Final[float] = 1.0

TRAIN_DEVICE: Final[str] = "auto"

DEFAULT_SPLIT_FRACTIONS: Final[tuple[float, float, float]] = (0.70, 0.15, 0.15)
DEFAULT_PURGE_SECONDS: Final[int] = 0
DEFAULT_NEGATIVE_SAMPLE_EVERY: Final[int] = 24
DEFAULT_NEGATIVE_EXCLUSION_SECONDS: Final[int] = 30 * 60

DEFAULT_FINETUNE_EPOCHS: Final[int] = 20
DEFAULT_FINETUNE_BATCH_SIZE: Final[int] = 32
DEFAULT_FINETUNE_LEARNING_RATE: Final[float] = 1e-4
DEFAULT_BACKBONE_LR_MULTIPLIER: Final[float] = 0.25
DEFAULT_FINETUNE_PATIENCE: Final[int] = 5
DEFAULT_REPLAY_SAMPLES_PER_CLASS: Final[int] = 256
DEFAULT_HEAD_ONLY_EPOCHS: Final[int] = 2
DEFAULT_VALIDATION_LOSS_TOLERANCE: Final[float] = 0.01
DEFAULT_FINETUNE_MAX_GRADIENT_NORM: Final[float] = 0.5

DEFAULT_SCALING_METHOD: Final[str] = "standard"
DEFAULT_SCALING_CLIP_VALUE: Final[float] = 10.0
MIN_SCALING_VALUE: Final[float] = 1e-8
SCALER_FIT_SCOPE: Final[str] = "TRAIN_SPLIT_ONLY"


# ============================================================================
# AUTONOMOUS CONFIGURATION VALIDATION
# ============================================================================

def validate_autonomous_configuration() -> None:
    """Validate the model, feature, dataset and training contracts."""
    train_device = str(TRAIN_DEVICE).strip().lower()
    if train_device not in {"auto", "cpu", "cuda"}:
        is_indexed_cuda = (
            train_device.startswith("cuda:")
            and train_device[5:].isdigit()
        )
        if not is_indexed_cuda:
            raise RuntimeError(
                "TRAIN_DEVICE must be 'auto', 'cpu', 'cuda' or a CUDA device such as 'cuda:0'."
            )

    if MODEL_FORMAT_VERSION <= 0 or AUTONOMOUS_DATASET_SCHEMA_VERSION <= 0:
        raise RuntimeError("Autonomous schema versions must be positive.")
    if MODEL_TARGET_SCHEMA != "AUTONOMOUS_ACTION_ENTRY_SL_TP_V2":
        raise RuntimeError("The autonomous model target schema is invalid.")
    if ACTION_CLASSES != ("BUY", "SELL"):
        raise RuntimeError("Autonomous action classes must be BUY and SELL.")
    if ACTION_TO_INDEX != {"BUY": 0, "SELL": 1}:
        raise RuntimeError("Autonomous action indexes must be BUY=0 and SELL=1.")
    if INDEX_TO_ACTION != {0: "BUY", 1: "SELL"}:
        raise RuntimeError("Autonomous inverse action indexes are inconsistent.")
    if DIRECTION_TO_ACTION != {"LONG": "BUY", "SHORT": "SELL"}:
        raise RuntimeError("Autonomous direction aliases are inconsistent.")
    if PRICE_TARGET_FIELDS != ("entry", "stop_loss", "take_profit"):
        raise RuntimeError("Autonomous price target fields are invalid.")
    if PRICE_TARGET_UNITS != "ATR_OFFSETS_FROM_LAST_CLOSED_CLOSE":
        raise RuntimeError("Autonomous price target units are invalid.")
    if MODEL_OUTPUT_HEADS != ("action_head", "price_head", "outcome_head"):
        raise RuntimeError("Autonomous model output heads are inconsistent.")
    if COMBINED_MARKET_FEATURE_SCHEMA_KIND != "MARKET_PRICE_ACTION_POINT_IN_TIME":
        raise RuntimeError("The combined feature schema kind is invalid.")
    if AUTONOMOUS_FEATURE_SCHEMA_KIND != COMBINED_MARKET_FEATURE_SCHEMA_KIND:
        raise RuntimeError("Autonomous and combined feature schema kinds must match.")
    if AUTONOMOUS_FEATURE_SCHEMA_VERSION != COMBINED_MARKET_FEATURE_SCHEMA_VERSION:
        raise RuntimeError("Autonomous and combined feature schema versions must match.")
    if MODEL_FEATURE_SCHEMA_NAME != COMBINED_MARKET_FEATURE_SCHEMA_KIND:
        raise RuntimeError("The model feature schema name is inconsistent.")
    if MODEL_FEATURE_SCHEMA_VERSION != COMBINED_MARKET_FEATURE_SCHEMA_VERSION:
        raise RuntimeError("The model feature schema version is inconsistent.")
    if min(
        MARKET_FEATURE_SCHEMA_VERSION,
        PRICE_ACTION_SCHEMA_VERSION,
        COMBINED_MARKET_FEATURE_SCHEMA_VERSION,
        SCALING_SCHEMA_VERSION,
    ) <= 0:
        raise RuntimeError("Feature and scaling schema versions must be positive.")
    if PRICE_ACTION_FEATURES_PER_TIMEFRAME <= 0:
        raise RuntimeError("Price Action feature count must be positive.")
    if PRICE_ACTION_VALIDITY_MASKS_PER_FEATURE != 1:
        raise RuntimeError("Each Price Action feature must have exactly one validity mask.")
    if tuple(MODEL_INPUT_TIMEFRAME_ORDER) != tuple(SUPPORTED_TIMEFRAMES):
        raise RuntimeError("Autonomous feature timeframe order does not match runtime settings.")
    expected_market_feature_count = (
        len(MODEL_INPUT_TIMEFRAME_ORDER) * MARKET_FEATURES_PER_TIMEFRAME
        + CALENDAR_FEATURE_COUNT
    )
    expected_price_action_feature_count = (
        len(MODEL_INPUT_TIMEFRAME_ORDER)
        * PRICE_ACTION_FEATURES_PER_TIMEFRAME
        * (1 + PRICE_ACTION_VALIDITY_MASKS_PER_FEATURE)
    )
    if MARKET_STATE_FEATURE_COUNT != expected_market_feature_count:
        raise RuntimeError("Market state feature count is inconsistent.")
    if PRICE_ACTION_STATE_FEATURE_COUNT != expected_price_action_feature_count:
        raise RuntimeError("Price Action state feature count is inconsistent.")
    if MODEL_INPUT_FEATURE_COUNT != expected_market_feature_count + expected_price_action_feature_count:
        raise RuntimeError("Combined model input feature count is inconsistent.")
    if AUTONOMOUS_FEATURE_COUNT != MODEL_INPUT_FEATURE_COUNT:
        raise RuntimeError("Autonomous feature count does not match the model input width.")
    if not 0.5 < DEFAULT_ACTION_CONFIDENCE_THRESHOLD <= 1.0:
        raise RuntimeError("A binary action confidence threshold must be greater than 0.5 and at most 1.0.")
    if MIN_PRICE_DISTANCE_ATR <= 0.0:
        raise RuntimeError("Minimum ATR price distance must be positive.")
    if any(int(size) <= 0 for size in DEFAULT_HIDDEN_SIZES):
        raise RuntimeError("Model hidden layer sizes must be positive.")
    if not 0.0 <= DEFAULT_DROPOUT_1 < 1.0 or not 0.0 <= DEFAULT_DROPOUT_2 < 1.0:
        raise RuntimeError("Model dropout values must be in the range [0, 1).")
    if min(DEFAULT_ACTION_LOSS_WEIGHT, DEFAULT_PRICE_LOSS_WEIGHT, DEFAULT_OUTCOME_LOSS_WEIGHT) < 0.0:
        raise RuntimeError("Model loss weights cannot be negative.")
    if DEFAULT_ACTION_LOSS_WEIGHT + DEFAULT_PRICE_LOSS_WEIGHT + DEFAULT_OUTCOME_LOSS_WEIGHT <= 0.0:
        raise RuntimeError("At least one model loss weight must be positive.")
    if len(DEFAULT_SPLIT_FRACTIONS) != 3 or any(value <= 0.0 for value in DEFAULT_SPLIT_FRACTIONS):
        raise RuntimeError("Dataset split fractions must contain three positive values.")
    if abs(sum(DEFAULT_SPLIT_FRACTIONS) - 1.0) > 1e-9:
        raise RuntimeError("Dataset split fractions must sum to one.")
    if DEFAULT_SCALING_METHOD not in {"standard", "robust"}:
        raise RuntimeError("Unsupported default scaling method.")
    if DEFAULT_SCALING_CLIP_VALUE <= 0.0 or MIN_SCALING_VALUE <= 0.0:
        raise RuntimeError("Scaling clip and minimum scale values must be positive.")


validate_autonomous_configuration()
