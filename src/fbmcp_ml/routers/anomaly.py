"""Router for /v1/anomaly/detect."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from fbmcp_ml.auth import require_service_token
from fbmcp_ml.config import Settings, get_settings
from fbmcp_ml.engines.anomaly import run_anomaly_detection
from fbmcp_ml.schemas.anomaly import AnomalyDetectRequest, AnomalyDetectResponse

router = APIRouter(
    prefix="/v1/anomaly",
    tags=["anomaly"],
    dependencies=[Depends(require_service_token)],
)


@router.post("/detect", response_model=AnomalyDetectResponse)
def detect_anomalies(
    request: AnomalyDetectRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> AnomalyDetectResponse:
    if len(request.points) > settings.max_points:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum allowed points ({settings.max_points})",
        )
    return run_anomaly_detection(request)
