from __future__ import annotations

import numpy as np
import pytest

from src.dataset.loader import make_sine_series, split_history_future


def test_sine_series_has_the_requested_length():
    series = make_sine_series(length=128, period=12.0)
    assert series.values.shape == (128,)
    assert series.season_length == 12


def test_split_keeps_the_tail_as_ground_truth():
    series = make_sine_series(length=100, period=10.0)
    history, truth = split_history_future(series, horizon=20, context_length=50)
    assert history.shape == (50,)
    assert truth.shape == (20,)
    assert np.allclose(truth, series.values[-20:])
    assert np.allclose(history, series.values[-70:-20])


def test_split_rejects_a_horizon_longer_than_the_series():
    series = make_sine_series(length=32, period=8.0)
    with pytest.raises(ValueError):
        split_history_future(series, horizon=64)
