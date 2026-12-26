"""Router for /v1/patterns/cluster."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from fbmcp_ml.auth import require_service_token
from fbmcp_ml.config import Settings, get_settings
from fbmcp_ml.engines.patterns import run_pattern_clustering
from fbmcp_ml.schemas.patterns import PatternClusterRequest, PatternClusterResponse

router = APIRouter(
    prefix="/v1/patterns",
    tags=["patterns"],
    dependencies=[Depends(require_service_token)],
)


@router.post("/cluster", response_model=PatternClusterResponse)
def cluster_patterns(
    request: PatternClusterRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> PatternClusterResponse:
    if len(request.lines) > settings.max_points:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum allowed lines ({settings.max_points})",
        )
    return run_pattern_clustering(request)
