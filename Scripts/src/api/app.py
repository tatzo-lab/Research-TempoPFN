"""Assembly and lifecycle only; the endpoints live in src/api/routers."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api import deps
from src.api.routers import health, inference, series, visualize


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the weights once at start-up, unless a pipeline was already injected.
    if not deps.has_pipeline():
        from src.model.pipeline import build_pipeline

        deps.set_pipeline(build_pipeline(num_threads=int(os.environ.get("TSF_THREADS", "4"))))
    yield


app = FastAPI(title="TempoPFN zero-shot forecasting", version="1.0.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(series.router)
app.include_router(inference.router)
app.include_router(visualize.router)
