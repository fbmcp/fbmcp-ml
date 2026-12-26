"""Router for /v1/matching/link."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from fbmcp_ml.auth import require_service_token
from fbmcp_ml.config import Settings, get_settings
from fbmcp_ml.engines.matching import TooManyPairsError, run_matching
from fbmcp_ml.schemas.matching import MatchRequest, MatchResponse

router = APIRouter(
    prefix="/v1/matching",
    tags=["matching"],
    dependencies=[Depends(require_service_token)],
)


@router.post("/link", response_model=MatchResponse)
def link_records(
    request: MatchRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> MatchResponse:
    if len(request.records) > settings.max_matching_records:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum allowed records ({settings.max_matching_records})",
        )
    try:
        return run_matching(request, settings.max_matching_pairs)
    except TooManyPairsError as ex:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(ex)
        ) from ex
