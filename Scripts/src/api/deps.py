"""The only place that knows which model the API serves."""
from __future__ import annotations

import os

_PIPELINE = None


def set_pipeline(pipeline) -> None:
    """Inject a pipeline (used by the lifespan hook and by the tests)."""
    global _PIPELINE
    _PIPELINE = pipeline


def has_pipeline() -> bool:
    return _PIPELINE is not None


def get_pipeline():
    """Build the pipeline on first use unless one was injected."""
    global _PIPELINE
    if _PIPELINE is None:
        from src.model.pipeline import build_pipeline

        _PIPELINE = build_pipeline(num_threads=int(os.environ.get("TSF_THREADS", "4")))
    return _PIPELINE
