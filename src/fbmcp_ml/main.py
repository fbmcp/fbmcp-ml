"""FastAPI application entrypoint for fbmcp-ml."""

from fastapi import FastAPI

from fbmcp_ml import __version__
from fbmcp_ml.routers.anomaly import router as anomaly_router
from fbmcp_ml.routers.attribution import router as attribution_router
from fbmcp_ml.routers.forecast import router as forecast_router
from fbmcp_ml.routers.matching import router as matching_router
from fbmcp_ml.routers.models import router as models_router
from fbmcp_ml.routers.patterns import router as patterns_router
from fbmcp_ml.routers.precursors import router as precursors_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="fbmcp-ml",
        description="Core domain-agnostic classical ML engine for the fbmcp suite.",
        version=__version__,
    )

    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["ops"])
    def readyz() -> dict[str, str]:
        return {"status": "ready", "version": __version__}

    app.include_router(anomaly_router)
    app.include_router(attribution_router)
    app.include_router(forecast_router)
    app.include_router(matching_router)
    app.include_router(models_router)
    app.include_router(patterns_router)
    app.include_router(precursors_router)

    return app


app = create_app()
