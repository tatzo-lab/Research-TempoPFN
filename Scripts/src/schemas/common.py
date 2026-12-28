"""Types shared by every layer. Depends on nothing else in this project."""
from __future__ import annotations

from typing import Protocol

import numpy as np
from pydantic import BaseModel, Field


class InferenceParams(BaseModel):
    """How to run one forecast. Shared by the experiment scripts and the API."""

    horizon: int = Field(96, ge=1, le=1024, description="number of future steps to predict")
    context_length: int | None = Field(
        None, ge=8, le=4096, description="trailing history to feed the model; None uses all of it"
    )
    frequency: str = Field("D", description="Frequency enum name in the upstream repo, e.g. D, H, W, M")
    num_threads: int = Field(2, ge=1, le=64, description="torch CPU threads")


class ForecastResult(BaseModel):
    """Quantile forecast in the original scale of the input series."""

    quantiles: list[float]
    values: list[list[float]] = Field(description="[horizon][num_quantiles] in input units")

    @property
    def median_index(self) -> int:
        return min(range(len(self.quantiles)), key=lambda i: abs(self.quantiles[i] - 0.5))

    def median(self) -> list[float]:
        i = self.median_index
        return [row[i] for row in self.values]

    def as_array(self) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float64)


class Forecaster(Protocol):
    """The minimal shape evaluation and the API depend on."""

    quantiles: list[float]

    def forecast(self, history: np.ndarray, params: InferenceParams) -> ForecastResult: ...
