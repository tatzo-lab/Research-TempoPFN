from __future__ import annotations

import numpy as np
import pytest

from src.dataset.loader import make_sine_series


@pytest.fixture(scope="session")
def sine_series():
    return make_sine_series(length=320, period=24.0, trend=0.0, seed=1)


@pytest.fixture(scope="session")
def pipeline():
    from src.model.pipeline import build_pipeline

    return build_pipeline(num_threads=2)


@pytest.fixture(scope="session")
def client(pipeline):
    from fastapi.testclient import TestClient

    from src.api import deps
    from src.api.app import app

    deps.set_pipeline(pipeline)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def short_history(sine_series) -> np.ndarray:
    return sine_series.values[:256].astype(np.float32)
