from __future__ import annotations

import torch
from fastapi import APIRouter

from src.api.deps import get_pipeline, has_pipeline
from src.schemas.contract import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    loaded = has_pipeline()
    parameters = None
    if loaded:
        from src.model.network import num_parameters

        parameters = num_parameters(get_pipeline().model)
    return HealthResponse(
        status="ok",
        model_loaded=loaded,
        num_parameters=parameters,
        device="cpu",
        torch_version=torch.__version__,
    )
