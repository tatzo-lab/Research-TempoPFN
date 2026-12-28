"""The container carries a `future_values` slot. It must not reach the prediction.

`src/model/preprocess.py` fills it with zeros at inference time; this checks that
filling it with the ground truth instead changes nothing.
"""
from __future__ import annotations

import numpy as np
import torch

from src.model.postprocess import to_forecast_result
from src.model.preprocess import build_container
from src.schemas.common import InferenceParams


def test_future_values_do_not_change_the_forecast(pipeline, sine_series):
    horizon = 16
    history = sine_series.values[:-horizon]
    truth = sine_series.values[-horizon:]
    params = InferenceParams(horizon=horizon, context_length=128, frequency="H")

    zeros_container = build_container(history, params)
    truth_container = build_container(history, params)
    truth_container.future_values = torch.from_numpy(
        np.asarray(truth, dtype=np.float32)
    ).reshape(1, horizon, 1)

    with torch.no_grad():
        zeros_output = pipeline.model(zeros_container)
        truth_output = pipeline.model(truth_container)

    zeros_forecast = to_forecast_result(pipeline.model, zeros_output).as_array()
    truth_forecast = to_forecast_result(pipeline.model, truth_output).as_array()
    assert np.allclose(zeros_forecast, truth_forecast, atol=1e-6)
