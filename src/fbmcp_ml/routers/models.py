"""Router for /v1/models (train, inspect, score, drift, delete)."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from fbmcp_ml.auth import require_service_token
from fbmcp_ml.config import Settings, get_settings
from fbmcp_ml.engines.risk import check_model_drift, score_risk_model, train_risk_model
from fbmcp_ml.registry.store import ModelRegistry
from fbmcp_ml.schemas.models import (
    DriftCheckRequest,
    DriftCheckResponse,
    ModelListResponse,
    ModelScoreRequest,
    ModelScoreResponse,
    ModelSummary,
    ModelTrainRequest,
    ModelTrainResponse,
)

router = APIRouter(
    prefix="/v1/models",
    tags=["models"],
    dependencies=[Depends(require_service_token)],
)


def get_registry(settings: Annotated[Settings, Depends(get_settings)]) -> ModelRegistry:
    return ModelRegistry(Path(settings.models_dir))


@router.get("", response_model=ModelListResponse)
def list_models(
    registry: Annotated[ModelRegistry, Depends(get_registry)],
) -> ModelListResponse:
    return ModelListResponse(models=registry.list_latest())


@router.post("", response_model=ModelTrainResponse)
def create_model(
    request: ModelTrainRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    registry: Annotated[ModelRegistry, Depends(get_registry)],
) -> ModelTrainResponse:
    if len(request.rows) > settings.max_training_rows:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum training rows ({settings.max_training_rows})",
        )
    return train_risk_model(request, registry)


@router.get("/{model_id}", response_model=ModelSummary)
def get_model(
    model_id: str,
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    version: int | None = Query(default=None, ge=1),
) -> ModelSummary:
    summary = registry.get_summary(model_id, version=version)
    if summary is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found",
        )
    return summary


@router.post("/{model_id}/score", response_model=ModelScoreResponse)
def score_model(
    model_id: str,
    request: ModelScoreRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    version: int | None = Query(default=None, ge=1),
) -> ModelScoreResponse:
    if len(request.rows) > settings.max_scoring_rows:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Payload exceeds maximum scoring rows ({settings.max_scoring_rows})",
        )
    stored = registry.load(model_id, version=version)
    if stored is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found",
        )
    return score_risk_model(stored, request)


@router.post("/{model_id}/drift", response_model=DriftCheckResponse)
def drift_model(
    model_id: str,
    request: DriftCheckRequest,
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    version: int | None = Query(default=None, ge=1),
) -> DriftCheckResponse:
    stored = registry.load(model_id, version=version)
    if stored is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found",
        )
    return check_model_drift(stored, request)


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_model(
    model_id: str,
    registry: Annotated[ModelRegistry, Depends(get_registry)],
) -> None:
    if not registry.delete(model_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found",
        )
