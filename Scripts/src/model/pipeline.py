"""One forecast, end to end: history array in, quantile forecast out."""
from __future__ import annotations

import time

import numpy as np
import torch

from src.model.network import build_model
from src.model.postprocess import to_forecast_result
from src.model.preprocess import build_container
from src.schemas.common import ForecastResult, InferenceParams


class TempoPFNForecaster:
    """Satisfies `src.schemas.common.Forecaster`."""

    def __init__(self, num_threads: int = 2) -> None:
        self.model = build_model(num_threads=num_threads)
        self.quantiles = list(self.model.quantiles)
        self.last_seconds: float | None = None

    def forecast(self, history: np.ndarray, params: InferenceParams) -> ForecastResult:
        container = build_container(history, params)
        started = time.perf_counter()
        with torch.no_grad():
            output = self.model(container)
        self.last_seconds = time.perf_counter() - started
        return to_forecast_result(self.model, output)


def build_pipeline(num_threads: int = 2) -> TempoPFNForecaster:
    """The single place that knows which model is served. Swap this to change models."""
    return TempoPFNForecaster(num_threads=num_threads)
