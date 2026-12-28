"""Turning raw model output back into the units of the input series."""
from __future__ import annotations

import numpy as np
import torch

from src.schemas.common import ForecastResult


def to_forecast_result(model, output: dict, channel: int = 0) -> ForecastResult:
    """Undo the robust scaling the model applied to the history and drop the batch axis."""
    predictions = output["result"].to(torch.float32)
    predictions = model.scaler.inverse_scale(predictions, output["scale_statistics"])
    values = predictions[0, :, channel, :].detach().cpu().numpy().astype(np.float64)
    return ForecastResult(quantiles=list(model.quantiles), values=values.tolist())
