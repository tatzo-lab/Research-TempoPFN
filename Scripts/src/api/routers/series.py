"""Endpoints for the layers that need no model."""
from __future__ import annotations

import numpy as np
import torch
from fastapi import APIRouter, HTTPException

from src.api.deps import get_pipeline
from src.schemas.contract import NormalizeResponse, PreprocessResponse, SeriesRequest

router = APIRouter()


@router.post("/normalize", response_model=NormalizeResponse)
def normalize(request: SeriesRequest) -> NormalizeResponse:
    """dataset layer: drop non-finite points and report what was removed."""
    values = np.asarray(request.values, dtype=np.float64)
    finite = np.isfinite(values)
    cleaned = values[finite]
    if len(cleaned) < 8:
        raise HTTPException(status_code=422, detail="fewer than 8 finite points remain")
    return NormalizeResponse(length=int(len(cleaned)), num_nan=int((~finite).sum()),
                             values=cleaned.tolist())


@router.post("/preprocess", response_model=PreprocessResponse)
def preprocess(request: SeriesRequest) -> PreprocessResponse:
    """model/preprocess layer: the container and the robust scaling the model will apply."""
    from src.model.preprocess import build_container

    pipeline = get_pipeline()
    container = build_container(np.asarray(request.values, dtype=np.float32), request.params)
    with torch.no_grad():
        statistics = pipeline.model.scaler.compute_statistics(container.history_values, None)
        scaled = pipeline.model.scaler.scale(container.history_values, statistics)
    return PreprocessResponse(
        context_length=int(container.history_values.shape[1]),
        horizon=int(container.future_values.shape[1]),
        center=float(statistics["median"].reshape(-1)[0]),
        scale=float(statistics["iqr"].reshape(-1)[0]),
        scaled_tail=scaled[0, -16:, 0].tolist(),
    )
