# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse

if __package__:
    from . import models as model_service
    from .chart import TIMEFRAME_SECONDS
    from .config import (
        AUTONOMOUS_MODEL_TARGET_SCHEMA,
        DEFAULT_MARKET,
        DEFAULT_PROBABILITY_THRESHOLD,
        FRONTEND_CSS_CANDIDATES,
        FRONTEND_DIR,
        FRONTEND_HTML_CANDIDATES,
        FRONTEND_JS_CANDIDATES,
        FRONTEND_MODULE_FILES,
        IMAGES_DIR,
        LOGGER,
        RUNTIME_REGISTRY,
        WEB_MODE,
    )
    from .exports import download_export_file
else:
    import models as model_service
    from chart import TIMEFRAME_SECONDS
    from config import (
        AUTONOMOUS_MODEL_TARGET_SCHEMA,
        DEFAULT_MARKET,
        DEFAULT_PROBABILITY_THRESHOLD,
        FRONTEND_CSS_CANDIDATES,
        FRONTEND_DIR,
        FRONTEND_HTML_CANDIDATES,
        FRONTEND_JS_CANDIDATES,
        FRONTEND_MODULE_FILES,
        IMAGES_DIR,
        LOGGER,
        RUNTIME_REGISTRY,
        WEB_MODE,
    )
    from exports import download_export_file


# ============================================================================
# ROUTER
# ============================================================================

router = APIRouter()


# ============================================================================
# FRONTEND FILE HELPERS
# ============================================================================

def _find_frontend_file(
    candidates: tuple[str, ...],
) -> Optional[Path]:
    """Find the first available frontend file from the configured candidates."""
    frontend_root = FRONTEND_DIR.resolve()

    for filename in candidates:
        candidate = frontend_root / filename

        if candidate.is_file():
            resolved_candidate = candidate.resolve()

            if resolved_candidate.parent == frontend_root:
                return resolved_candidate

    return None


# ============================================================================
# API CONFIGURATION
# ============================================================================

@router.get("/api/config")
async def get_config() -> Dict[str, Any]:
    """Return frontend configuration and supported application features."""
    return {
        "web_mode": WEB_MODE,
        "default_market": DEFAULT_MARKET,
        "supported_timeframes": sorted(TIMEFRAME_SECONDS),
        "model_target": AUTONOMOUS_MODEL_TARGET_SCHEMA,
        "probability_threshold": DEFAULT_PROBABILITY_THRESHOLD,
        "supported_ai_actions": [
            "prepare_ai_data",
            "training",
            "evaluation",
            "testing",
            "testing_models",
            "select_testing_model",
            "export_model",
            "trade_display_source",
            "stop_testing",
            "historical_test",
            "approve_model",
            "reload_model",
            "timeline",
        ],
    }


# ============================================================================
# HEALTH CHECK
# ============================================================================

@router.get("/api/health")
async def health_check() -> Dict[str, Any]:
    """Return the current backend health and runtime information."""
    return {
        "status": "ok",
        "web_mode": WEB_MODE,
        "active_runtimes": len(RUNTIME_REGISTRY),
        "ai_facade_available": model_service.ai is not None,
        "ai_target": AUTONOMOUS_MODEL_TARGET_SCHEMA,
    }


# ============================================================================
# EXPORT DOWNLOAD ENDPOINT
# ============================================================================

@router.get("/api/export-download/{token}")
async def export_download(token: str):
    """Serve one temporary export file through a single-use token."""
    return await download_export_file(token)


# ============================================================================
# FRONTEND HTML
# ============================================================================

@router.get("/")
@router.get("/frontend.html")
async def frontend_page():
    """Serve the main frontend HTML page."""
    frontend_file = _find_frontend_file(
        FRONTEND_HTML_CANDIDATES
    )

    if frontend_file is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": "Frontend file was not found.",
                "expected": list(FRONTEND_HTML_CANDIDATES),
            },
        )

    return FileResponse(frontend_file)


# ============================================================================
# FRONTEND JAVASCRIPT
# ============================================================================

@router.get("/frontend.js")
async def frontend_script():
    """Serve the main frontend JavaScript file."""
    frontend_file = _find_frontend_file(
        FRONTEND_JS_CANDIDATES
    )

    if frontend_file is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": "Frontend JavaScript file was not found."
            },
        )

    return FileResponse(
        frontend_file,
        media_type="application/javascript",
    )


# ============================================================================
# FRONTEND CSS
# ============================================================================

@router.get("/frontend.css")
async def frontend_styles():
    """Serve the main frontend stylesheet."""
    frontend_file = _find_frontend_file(
        FRONTEND_CSS_CANDIDATES
    )

    if frontend_file is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": "Frontend CSS file was not found."
            },
        )

    return FileResponse(
        frontend_file,
        media_type="text/css",
    )


# ============================================================================
# FRONTEND IMAGES
# ============================================================================

@router.get("/images/{filename:path}")
async def frontend_image(filename: str):
    """Serve an image while preventing access outside the images directory."""
    images_root = IMAGES_DIR.resolve()

    requested = (
        images_root / filename
    ).resolve()

    if (
        images_root not in requested.parents
        or not requested.is_file()
    ):
        return JSONResponse(
            status_code=404,
            content={
                "error": "Image was not found."
            },
        )

    return FileResponse(requested)


# ============================================================================
# FRONTEND JAVASCRIPT MODULES
# ============================================================================

@router.get("/{filename}")
async def frontend_module(filename: str):
    """Serve only explicitly allowed frontend JavaScript modules."""
    if filename not in FRONTEND_MODULE_FILES:
        return JSONResponse(
            status_code=404,
            content={
                "error": "Frontend module was not found."
            },
        )

    frontend_root = FRONTEND_DIR.resolve()

    requested = (
        frontend_root / filename
    ).resolve()

    if (
        requested.parent != frontend_root
        or not requested.is_file()
    ):
        return JSONResponse(
            status_code=404,
            content={
                "error": f"Frontend module {filename} was not found."
            },
        )

    return FileResponse(
        requested,
        media_type="application/javascript",
    )