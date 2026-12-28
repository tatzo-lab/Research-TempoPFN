from __future__ import annotations

import numpy as np

from src.evaluation import metrics as M
from src.model.network import num_parameters
from src.schemas.common import InferenceParams


def test_checkpoint_has_the_expected_size(pipeline):
    assert 40e6 < num_parameters(pipeline.model) < 44e6


def test_forecast_shape_and_quantile_order(pipeline, short_history):
    params = InferenceParams(horizon=24, context_length=None, frequency="H")
    forecast = pipeline.forecast(short_history, params)
    array = forecast.as_array()
    assert array.shape == (24, len(forecast.quantiles))
    assert np.all(np.diff(array, axis=1) >= -1e-6), "quantiles must not cross"


def test_forecast_beats_the_random_walk_on_a_clean_sine(pipeline, sine_series):
    horizon = 24
    history = sine_series.values[:-horizon]
    truth = sine_series.values[-horizon:]
    params = InferenceParams(horizon=horizon, context_length=None, frequency="H")
    median = np.asarray(pipeline.forecast(history, params).median())
    assert M.mae(truth, median) < 0.5 * M.mae(truth, M.naive_last_value(history, horizon))


def test_context_length_truncates_the_history(pipeline, short_history):
    params = InferenceParams(horizon=8, context_length=64, frequency="H")
    forecast_short = pipeline.forecast(short_history, params)
    forecast_same = pipeline.forecast(short_history[-64:], params)
    assert np.allclose(forecast_short.as_array(), forecast_same.as_array(), atol=1e-5)
