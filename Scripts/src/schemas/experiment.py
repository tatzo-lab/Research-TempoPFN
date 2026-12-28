"""Configuration and results of one experiment run."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.schemas.common import ForecastResult, InferenceParams


@dataclass
class RunConfig:
    name: str
    params: InferenceParams
    repeats: int = 3
    warmup: int = 1
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """Internal container: keeps arrays, so it is a dataclass and not a pydantic model."""

    config: RunConfig
    history: np.ndarray
    forecast: ForecastResult
    truth: np.ndarray | None = None
    seconds: float | None = None
    seconds_all: list[float] = field(default_factory=list)
    peak_rss_mb: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
