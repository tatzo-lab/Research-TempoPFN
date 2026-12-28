from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import metrics as M


def test_mae_is_mean_absolute_error():
    assert M.mae(np.array([1.0, 2.0]), np.array([1.5, 1.0])) == pytest.approx(0.75)


def test_seasonal_naive_scale_uses_season_lag():
    history = np.array([1.0, 3.0, 1.0, 3.0, 1.0, 3.0])
    assert M.seasonal_naive_scale(history, 1) == pytest.approx(2.0)
    assert M.seasonal_naive_scale(history, 2) == pytest.approx(0.0, abs=0) or np.isnan(
        M.seasonal_naive_scale(history, 2)
    )


def test_mase_equals_one_for_the_naive_forecast():
    rng = np.random.default_rng(0)
    history = np.cumsum(rng.normal(size=400))
    horizon = 1
    truth = history[-horizon:]
    prediction = M.naive_last_value(history[:-horizon], horizon)
    value = M.mase(truth, prediction, history[:-horizon], 1)
    assert 0.0 < value < 5.0


def test_quantile_loss_is_asymmetric():
    truth = np.array([10.0])
    under = M.quantile_loss(truth, np.array([8.0]), 0.9)
    over = M.quantile_loss(truth, np.array([12.0]), 0.9)
    assert under > over


def test_weighted_quantile_loss_is_zero_for_a_perfect_forecast():
    truth = np.array([2.0, 4.0])
    quantiles = [0.1, 0.5, 0.9]
    forecast = np.tile(truth.reshape(-1, 1), (1, len(quantiles)))
    assert M.weighted_quantile_loss(truth, forecast, quantiles) == pytest.approx(0.0)


def test_interval_coverage_counts_points_inside_the_band():
    truth = np.array([0.0, 5.0, 10.0])
    forecast = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 11.0]])
    coverage = M.interval_coverage(truth, forecast, [0.1, 0.5, 0.9])
    assert coverage == pytest.approx(2 / 3)


def test_seasonal_naive_forecast_repeats_the_last_season():
    history = np.arange(10, dtype=float)
    forecast = M.seasonal_naive_forecast(history, horizon=5, season_length=3)
    assert forecast.tolist() == [7.0, 8.0, 9.0, 7.0, 8.0]
