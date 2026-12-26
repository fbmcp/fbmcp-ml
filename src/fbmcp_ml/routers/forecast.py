"""Router for /v1/forecast/predict and /v1/forecast/pace."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from fbmcp_ml.auth import require_service_token
from fbmcp_ml.config import Settings, get_settings
from fbmcp_ml.engines.forecast import run_forecast_predict, run_pace_forecast
from fbmcp_ml.schemas.forecast import (
    ForecastPredictRequest,
    ForecastPredictResponse,
    PaceForecastRequest,
    PaceForecastResponse,
)

router = APIRouter(
    prefix="/v1/forecast",
    tags=["forecast"],
    dependencies=[Depends(require_service_token)],
)


@router.post("/predict", response_model=ForecastPredictResponse)
def predict_forecast(
    request: ForecastPredictRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ForecastPredictResponse:
    if len(request.points) > settings.max_points:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum allowed points ({settings.max_points})",
        )
    return run_forecast_predict(request)


@router.post("/pace", response_model=PaceForecastResponse)
def predict_pace(
    request: PaceForecastRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> PaceForecastResponse:
    if len(request.history) > settings.max_points:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum allowed history points ({settings.max_points})",
        )
    return run_pace_forecast(request)
