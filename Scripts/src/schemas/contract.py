"""External contract of the HTTP API. Kept separate from the internal result types."""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.schemas.common import InferenceParams


class SeriesRequest(BaseModel):
    values: list[float] = Field(min_length=8, description="observed history, oldest first")
    params: InferenceParams = InferenceParams()


class NormalizeResponse(BaseModel):
    length: int
    num_nan: int
    values: list[float]


class PreprocessResponse(BaseModel):
    context_length: int
    horizon: int
    center: float
    scale: float
    scaled_tail: list[float] = Field(description="last 16 scaled history points")


class InferResponse(BaseModel):
    quantiles: list[float]
    values: list[list[float]]
    median: list[float]
    seconds: float
    context_length: int
    horizon: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_parameters: int | None = None
    device: str
    torch_version: str
