from __future__ import annotations

import json

import numpy as np
import torch

from src.schemas.common import InferenceParams


def _payload(values: np.ndarray, **params) -> dict:
    return {"values": [float(v) for v in values],
            "params": InferenceParams(**params).model_dump()}


def _post_raw(client, path: str, payload: dict):
    """json.dumps keeps NaN and Infinity, which the httpx json= argument rejects."""
    return client.post(path, content=json.dumps(payload),
                       headers={"content-type": "application/json"})


def test_health_reports_a_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["device"] == "cpu"
    assert 40e6 < body["num_parameters"] < 44e6


def test_normalize_drops_non_finite_points(client, short_history):
    values = short_history.astype(float).tolist()
    values[3] = float("nan")
    response = _post_raw(client, "/normalize", {"values": values, "params": {}})
    body = response.json()
    assert body["num_nan"] == 1
    assert body["length"] == len(values) - 1


def test_preprocess_reports_the_robust_scaling(client, short_history):
    response = client.post("/preprocess", json=_payload(short_history, horizon=12, context_length=64))
    body = response.json()
    assert body["context_length"] == 64
    assert body["horizon"] == 12
    assert body["scale"] > 0
    assert len(body["scaled_tail"]) == 16
    # the upstream scaler centres on torch.median, which takes the lower of the two
    # middle values on an even-length window rather than averaging them
    expected = float(torch.median(torch.from_numpy(short_history[-64:])))
    assert abs(body["center"] - expected) < 1e-3


def test_infer_matches_the_pipeline(client, pipeline, short_history):
    params = dict(horizon=12, context_length=64, frequency="H")
    response = client.post("/infer", json=_payload(short_history, **params))
    body = response.json()
    local = pipeline.forecast(short_history, InferenceParams(**params)).as_array()
    assert np.allclose(np.asarray(body["values"]), local, atol=1e-5)
    assert body["horizon"] == 12
    assert len(body["median"]) == 12


def test_infer_rejects_non_finite_input(client, short_history):
    values = short_history.astype(float).tolist()
    values[0] = float("inf")
    response = _post_raw(client, "/infer", {"values": values, "params": {"horizon": 8}})
    assert response.status_code == 422


def test_visualize_returns_a_png_with_its_size(client, short_history):
    response = client.post("/visualize", json=_payload(short_history, horizon=12, context_length=64))
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert int(response.headers["X-Width"]) > 0
    assert int(response.headers["X-Height"]) > 0
