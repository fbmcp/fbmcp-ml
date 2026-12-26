"""Router for /v1/precursors/mine."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from fbmcp_ml.auth import require_service_token
from fbmcp_ml.config import Settings, get_settings
from fbmcp_ml.engines.precursors import run_precursor_mining
from fbmcp_ml.schemas.precursors import PrecursorMineRequest, PrecursorMineResponse

router = APIRouter(
    prefix="/v1/precursors",
    tags=["precursors"],
    dependencies=[Depends(require_service_token)],
)


@router.post("/mine", response_model=PrecursorMineResponse)
def mine_precursors(
    request: PrecursorMineRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> PrecursorMineResponse:
    if len(request.events) > settings.max_points:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum allowed events ({settings.max_points})",
        )
    return run_precursor_mining(request)
