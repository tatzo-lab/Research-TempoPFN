from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Response

from src.api.deps import get_pipeline
from src.reporting.figures import plot_forecast
from src.schemas.contract import SeriesRequest

router = APIRouter()


@router.post("/visualize", responses={200: {"content": {"image/png": {}}}})
def visualize(request: SeriesRequest) -> Response:
    """reporting layer: the same figure the experiment scripts write, as a PNG."""
    values = np.asarray(request.values, dtype=np.float64)
    forecast = get_pipeline().forecast(values.astype(np.float32), request.params)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "forecast.png"
        plot_forecast(
            history=values, forecast=forecast.as_array(), quantiles=forecast.quantiles,
            title=f"context {request.params.context_length or len(values)} "
                  f"-> horizon {request.params.horizon}",
            output_path=path,
        )
        payload = path.read_bytes()
    from PIL import Image
    import io

    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
    return Response(content=payload, media_type="image/png",
                    headers={"X-Width": str(width), "X-Height": str(height)})
