
# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import logging
import math
import os
import sys

from pathlib import Path
from typing import Any, Dict


# ============================================================================
# PROJECT PATHS
# ============================================================================

APP_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = (
    APP_DIR.parent
    if APP_DIR.name.casefold() == "backend"
    else APP_DIR
)

_PROJECT_ROOT_STRING = str(PROJECT_ROOT)

if _PROJECT_ROOT_STRING not in sys.path:
    sys.path.insert(
        1 if sys.path else 0,
        _PROJECT_ROOT_STRING,
    )


# ============================================================================
# INTERNAL MODULE IMPORTS
# ============================================================================

if __package__:
    from .chart import ChartService, TIMEFRAME_SECONDS
    from .runtime import RuntimeRegistry
    from .webmode import WEB_MODE
    from . import trading as trading_engine

else:
    from chart import ChartService, TIMEFRAME_SECONDS
    from runtime import RuntimeRegistry
    from webmode import WEB_MODE
    import trading as trading_engine


# ============================================================================
# LOGGER CONFIGURATION
# ============================================================================

LOGGER = logging.getLogger("spectline.backend")

LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False

if not any(
    getattr(handler, "_spectline_backend_console", False)
    for handler in LOGGER.handlers
):
    console_handler = logging.StreamHandler(sys.stdout)

    console_handler.setLevel(logging.INFO)

    console_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    console_handler._spectline_backend_console = True

    LOGGER.addHandler(console_handler)


# ============================================================================
# APPLICATION DIRECTORIES
# ============================================================================

FRONTEND_DIR = PROJECT_ROOT / "frontend"
IMAGES_DIR = PROJECT_ROOT / "IMAGES"


# ============================================================================
# TRADING CONFIGURATION
# ============================================================================

DEFAULT_MARKET = os.getenv(
    "SPECTLINE_DEFAULT_MARKET",
    "EURUSD",
).strip().upper()

DEFAULT_TIMEFRAME = os.getenv(
    "SPECTLINE_DEFAULT_TIMEFRAME",
    "H1",
).strip().upper()

DEFAULT_PROBABILITY_THRESHOLD = float(
    os.getenv(
        "SPECTLINE_PROBABILITY_THRESHOLD",
        "0.60",
    )
)

if (
    not math.isfinite(DEFAULT_PROBABILITY_THRESHOLD)
    or not 0.5 < DEFAULT_PROBABILITY_THRESHOLD <= 1.0
):
    raise ValueError(
        "SPECTLINE_PROBABILITY_THRESHOLD must be greater than 0.5 "
        "and at most 1.0 for the two-class autonomous model."
    )

STARTING_BALANCE = float(
    os.getenv(
        "SPECTLINE_STARTING_BALANCE",
        "100000",
    )
)

MANUAL_RISK_PERCENT = float(
    os.getenv(
        "SPECTLINE_MANUAL_RISK_PERCENT",
        "1.0",
    )
)

LEVEL_RECALC_INTERVAL = int(
    os.getenv(
        "SPECTLINE_LEVEL_RECALC_INTERVAL",
        "20",
    )
)


# ============================================================================
# SHARED APPLICATION OBJECTS
# ============================================================================

RUNTIME_REGISTRY = RuntimeRegistry()

CHART_SERVICE = ChartService()

TRADING_CONFIG = trading_engine.TradingConfig()


# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

MODEL_OPERATION_TASKS = (
    "training",
    "evaluation",
    "historical_test",
)

AUTONOMOUS_MODEL_TARGET_SCHEMA = (
    "AUTONOMOUS_ACTION_ENTRY_SL_TP_V2"
)

AUTONOMOUS_MODEL_FORMAT_VERSION = 7


# ============================================================================
# ASYNC LOCKS
# ============================================================================

CHART_IO_LOCK = asyncio.Lock()

LEARNING_ARCHIVE_LOCKS: Dict[str, asyncio.Lock] = {}


# ============================================================================
# EXPORT CONFIGURATION
# ============================================================================

EXPORT_DOWNLOAD_TTL_SECONDS = 15 * 60

EXPORT_DOWNLOAD_TOKENS: Dict[str, Dict[str, Any]] = {}

EXPORT_LOCKS: Dict[str, asyncio.Lock] = {}


# ============================================================================
# FRONTEND CONFIGURATION
# ============================================================================

FRONTEND_HTML_CANDIDATES = (
    "frontend.html",
)

FRONTEND_JS_CANDIDATES = (
    "frontend.js",
)

FRONTEND_MODULE_FILES = frozenset({
    "state.js",
    "chart.js",
    "results.js",
    "learning.js",
    "geometry.js",
    "gestures.js",
    "socket.js",
    "testing.js",
    "export.js",
})

FRONTEND_CSS_CANDIDATES = (
    "frontend.css",
)
