from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter, HTTPException

from src.api.deps import get_pipeline
from src.schemas.contract import InferResponse, SeriesRequest

router = APIRouter()


@router.post("/infer", response_model=InferResponse)
def infer(request: SeriesRequest) -> InferResponse:
    """model/pipeline layer: the quantile forecast, in the units of the input."""
    values = np.asarray(request.values, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise HTTPException(status_code=422, detail="values must be finite; call /normalize first")
    pipeline = get_pipeline()
    started = time.perf_counter()
    forecast = pipeline.forecast(values, request.params)
    seconds = time.perf_counter() - started
    context = request.params.context_length or len(values)
    return InferResponse(
        quantiles=forecast.quantiles,
        values=forecast.values,
        median=forecast.median(),
        seconds=seconds,
        context_length=int(min(context, len(values))),
        horizon=request.params.horizon,
    )
