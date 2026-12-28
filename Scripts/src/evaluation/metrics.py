"""Forecast accuracy metrics. Definitions stay specific to this paper's setting."""
from __future__ import annotations

import numpy as np


def mae(truth: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(truth) - np.asarray(prediction))))


def seasonal_naive_scale(history: np.ndarray, season_length: int) -> float:
    """In-sample MAE of the seasonal naive forecast: the denominator of MASE."""
    history = np.asarray(history, dtype=np.float64)
    m = max(1, int(season_length))
    if len(history) <= m:
        raise ValueError(f"history of length {len(history)} is too short for season_length {m}")
    diffs = np.abs(history[m:] - history[:-m])
    scale = float(np.mean(diffs))
    return scale if scale > 0 else float("nan")


def mase(truth: np.ndarray, prediction: np.ndarray, history: np.ndarray, season_length: int) -> float:
    """MAE divided by the in-sample seasonal naive MAE. 1.0 means as good as that baseline."""
    return mae(truth, prediction) / seasonal_naive_scale(history, season_length)


def quantile_loss(truth: np.ndarray, prediction: np.ndarray, quantile: float) -> float:
    """Pinball loss, summed over the horizon."""
    error = np.asarray(truth, dtype=np.float64) - np.asarray(prediction, dtype=np.float64)
    return float(np.sum(np.maximum(quantile * error, (quantile - 1.0) * error)))


def weighted_quantile_loss(truth: np.ndarray, forecast: np.ndarray, quantiles: list[float]) -> float:
    """Mean pinball loss over the quantile levels, normalised by the scale of the target.

    WQL = mean_q [ 2 * sum_t QL_q ] / sum_t |y_t|
    """
    truth = np.asarray(truth, dtype=np.float64)
    denominator = float(np.sum(np.abs(truth)))
    if denominator == 0:
        return float("nan")
    losses = [2.0 * quantile_loss(truth, forecast[:, i], q) for i, q in enumerate(quantiles)]
    return float(np.mean(losses) / denominator)


def interval_coverage(truth: np.ndarray, forecast: np.ndarray, quantiles: list[float],
                      lower: float = 0.1, upper: float = 0.9) -> float:
    """Share of the horizon that falls inside the given quantile band."""
    i_low = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - lower))
    i_high = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - upper))
    inside = (truth >= forecast[:, i_low]) & (truth <= forecast[:, i_high])
    return float(np.mean(inside))


def naive_last_value(history: np.ndarray, horizon: int) -> np.ndarray:
    """Random-walk baseline: repeat the last observation."""
    return np.full(horizon, float(np.asarray(history)[-1]), dtype=np.float64)


def seasonal_naive_forecast(history: np.ndarray, horizon: int, season_length: int) -> np.ndarray:
    """Repeat the last full season."""
    history = np.asarray(history, dtype=np.float64)
    m = max(1, int(season_length))
    if m == 1:
        return naive_last_value(history, horizon)
    season = history[-m:]
    reps = int(np.ceil(horizon / m))
    return np.tile(season, reps)[:horizon]
