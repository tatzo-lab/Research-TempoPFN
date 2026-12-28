"""Turning arrays into the bytes an HTTP response carries."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np


def png_bytes_from_path(path: str | Path) -> bytes:
    return Path(path).read_bytes()


def series_csv(values: np.ndarray, column: str = "value") -> str:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    buffer = io.StringIO()
    buffer.write(f"index,{column}\n")
    for index, value in enumerate(values):
        buffer.write(f"{index},{value:.6f}\n")
    return buffer.getvalue()


def forecast_csv(forecast: np.ndarray, quantiles: list[float]) -> str:
    forecast = np.asarray(forecast, dtype=np.float64)
    buffer = io.StringIO()
    buffer.write("step," + ",".join(f"q{q:g}" for q in quantiles) + "\n")
    for step, row in enumerate(forecast):
        buffer.write(f"{step}," + ",".join(f"{v:.6f}" for v in row) + "\n")
    return buffer.getvalue()
