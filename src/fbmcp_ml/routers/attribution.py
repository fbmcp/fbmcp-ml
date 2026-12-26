"""Router for /v1/attribution/explain."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from fbmcp_ml.auth import require_service_token
from fbmcp_ml.config import Settings, get_settings
from fbmcp_ml.engines.attribution import run_attribution_explain
from fbmcp_ml.schemas.attribution import AttributionExplainRequest, AttributionExplainResponse

router = APIRouter(
    prefix="/v1/attribution",
    tags=["attribution"],
    dependencies=[Depends(require_service_token)],
)


@router.post("/explain", response_model=AttributionExplainResponse)
def explain_attribution(
    request: AttributionExplainRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> AttributionExplainResponse:
    total_slices = len(request.baseline) + len(request.current)
    if total_slices > settings.max_slices:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum allowed slices ({settings.max_slices})",
        )
    return run_attribution_explain(request)
