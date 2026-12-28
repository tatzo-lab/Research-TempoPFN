"""Packing a history array into the model's input container.

The paper feeds history values plus GluonTS-style time features, and the future
positions carry time features only. The container below is what the upstream
model expects; the future slot is filled with zeros so that no future value can
reach the model (`src/tests/test_no_future_leakage.py` checks this).
"""
from __future__ import annotations

import numpy as np
import torch

from src.schemas.common import InferenceParams


def build_container(history: np.ndarray, params: InferenceParams, start: str = "2024-01-01T00:00:00"):
    from src.data.containers import BatchTimeSeriesContainer
    from src.data.frequency import Frequency

    history = np.asarray(history, dtype=np.float32).reshape(-1)
    if params.context_length is not None:
        history = history[-params.context_length :]
    history_values = torch.from_numpy(history).reshape(1, -1, 1)
    future_values = torch.zeros(1, params.horizon, 1, dtype=torch.float32)
    return BatchTimeSeriesContainer(
        history_values=history_values,
        future_values=future_values,
        start=[np.datetime64(start)],
        frequency=[Frequency[params.frequency]],
    )
