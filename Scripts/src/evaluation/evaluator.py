"""Running a forecast under measurement: timing, peak memory, metrics."""
from __future__ import annotations

import os
import threading
import time

import numpy as np

from src.evaluation import metrics as M
from src.schemas.common import ForecastResult, Forecaster
from src.schemas.experiment import RunConfig, RunResult

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def _current_rss_mb() -> float:
    with open("/proc/self/statm") as handle:
        resident_pages = int(handle.read().split()[1])
    return resident_pages * _PAGE_SIZE / 1e6


class _RssSampler:
    """Samples resident memory on a thread so the peak can be attributed to one call."""

    def __init__(self, interval: float = 0.01) -> None:
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _RssSampler:
        self.peak = _current_rss_mb()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, _current_rss_mb())
            time.sleep(self.interval)

    def __exit__(self, *_) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.peak = max(self.peak, _current_rss_mb())


def run_once(forecaster: Forecaster, history: np.ndarray, config: RunConfig) -> tuple[ForecastResult, float]:
    started = time.perf_counter()
    result = forecaster.forecast(history, config.params)
    return result, time.perf_counter() - started


def measure(forecaster: Forecaster, history: np.ndarray, config: RunConfig,
            truth: np.ndarray | None = None, season_length: int = 1) -> RunResult:
    """Warm up, then time `config.repeats` runs and keep the median."""
    for _ in range(config.warmup):
        run_once(forecaster, history, config)

    timings: list[float] = []
    forecast: ForecastResult | None = None
    with _RssSampler() as sampler:
        for _ in range(config.repeats):
            forecast, seconds = run_once(forecaster, history, config)
            timings.append(seconds)

    assert forecast is not None
    result = RunResult(
        config=config,
        history=np.asarray(history, dtype=np.float64),
        forecast=forecast,
        truth=None if truth is None else np.asarray(truth, dtype=np.float64),
        seconds=float(np.median(timings)),
        seconds_all=timings,
        peak_rss_mb=sampler.peak,
    )
    if truth is not None:
        result.metrics = score(result, season_length=season_length)
    return result


def score(result: RunResult, season_length: int = 1) -> dict[str, float]:
    """Point and probabilistic metrics, plus the two naive baselines."""
    assert result.truth is not None
    truth = result.truth
    array = result.forecast.as_array()
    median = np.asarray(result.forecast.median(), dtype=np.float64)
    horizon = len(truth)
    history = result.history
    scores = {
        "mae": M.mae(truth, median),
        "mase": M.mase(truth, median, history, season_length),
        "wql": M.weighted_quantile_loss(truth, array, result.forecast.quantiles),
        "coverage_80": M.interval_coverage(truth, array, result.forecast.quantiles),
        "mae_naive_last": M.mae(truth, M.naive_last_value(history, horizon)),
        "mae_seasonal_naive": M.mae(truth, M.seasonal_naive_forecast(history, horizon, season_length)),
    }
    scores["mase_naive_last"] = scores["mae_naive_last"] / M.seasonal_naive_scale(history, season_length)
    scores["mase_seasonal_naive"] = scores["mae_seasonal_naive"] / M.seasonal_naive_scale(history, season_length)
    return scores


def rolling_origins(values: np.ndarray, context: int, horizon: int, n_origins: int,
                    stride: int) -> list[int]:
    """Forecast start indices, latest first, spaced `stride` apart."""
    last = len(values) - horizon
    first_allowed = context
    origins = [last - i * stride for i in range(n_origins)]
    return sorted(o for o in origins if o >= first_allowed)


def rolling_evaluation(forecaster: Forecaster, values: np.ndarray, params_factory,
                       context: int, horizon: int, n_origins: int, stride: int,
                       season_length: int) -> dict[str, float]:
    """Repeat the same forecast at several cut-off points and average the scores.

    A single window is anecdotal on noisy series, so the article reports this instead.
    Directional accuracy compares the sign of (last predicted median - last observation)
    with the sign of the realised change over the same horizon.
    """
    values = np.asarray(values, dtype=np.float64)
    scores: dict[str, list[float]] = {}
    directional_hits: list[float] = []
    for origin in rolling_origins(values, context, horizon, n_origins, stride):
        history = values[max(0, origin - context) : origin]
        truth = values[origin : origin + horizon]
        forecast = forecaster.forecast(history, params_factory())
        array = forecast.as_array()
        median = np.asarray(forecast.median(), dtype=np.float64)
        window = {
            "mae": M.mae(truth, median),
            "mase": M.mase(truth, median, history, season_length),
            "mase_naive_last": M.mae(truth, M.naive_last_value(history, horizon))
            / M.seasonal_naive_scale(history, season_length),
            "wql": M.weighted_quantile_loss(truth, array, forecast.quantiles),
            "coverage_80": M.interval_coverage(truth, array, forecast.quantiles),
        }
        for key, value in window.items():
            scores.setdefault(key, []).append(value)
        predicted_direction = np.sign(median[-1] - history[-1])
        realised_direction = np.sign(truth[-1] - history[-1])
        directional_hits.append(float(predicted_direction == realised_direction))

    summary = {key: float(np.mean(vals)) for key, vals in scores.items()}
    summary["directional_accuracy"] = float(np.mean(directional_hits))
    summary["n_windows"] = float(len(directional_hits))
    return summary
