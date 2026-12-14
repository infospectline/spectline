# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

if __package__:
    from .config import (
        CHART_SERVICE,
        DEFAULT_MARKET,
        LOGGER,
        RUNTIME_REGISTRY,
        WEB_MODE,
    )
    from .routes import router as routes_router
    from .runtime import cancel_runtime_tasks
    from .sockets import router as sockets_router

else:
    from config import (
        CHART_SERVICE,
        DEFAULT_MARKET,
        LOGGER,
        RUNTIME_REGISTRY,
        WEB_MODE,
    )
    from routes import router as routes_router
    from runtime import cancel_runtime_tasks
    from sockets import router as sockets_router


# ============================================================================
# APPLICATION LIFECYCLE
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize backend services and release resources during shutdown."""
    LOGGER.info(
        "Starting Spectline backend. WEB_MODE=%s",
        WEB_MODE,
    )

    if not WEB_MODE:
        try:
            connected = await asyncio.to_thread(
                CHART_SERVICE.initialize_mt5,
                DEFAULT_MARKET,
            )

            LOGGER.info(
                "MT5 connected: %s",
                connected,
            )

        except Exception as error:
            LOGGER.warning(
                "MT5 initialization failed: %s",
                error,
            )

    yield

    for runtime in RUNTIME_REGISTRY.list_runtimes():
        try:
            await cancel_runtime_tasks(runtime)

        except Exception:
            LOGGER.exception(
                "Could not stop runtime tasks for %s",
                runtime.key,
            )

    try:
        CHART_SERVICE.shutdown_mt5()

    except Exception:
        LOGGER.exception(
            "Could not shut down MT5 cleanly."
        )

    LOGGER.info(
        "Spectline backend stopped."
    )


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="Spectline TradingBot",
    lifespan=lifespan,
)

app.include_router(
    routes_router,
)

app.include_router(
    sockets_router,
)


# ============================================================================
# COMMAND LINE ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend:app",
        host=os.getenv(
            "SPECTLINE_HOST",
            "127.0.0.1",
        ),
        port=int(
            os.getenv(
                "SPECTLINE_PORT",
                "8000",
            )
        ),
        reload=False,
    )