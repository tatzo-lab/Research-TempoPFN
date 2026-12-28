"""Article section "動作実験 / 公開実装の正弦波": the upstream sine-wave demo data, run on CPU.

Writes the input, the quantile output and the figure used in the article.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation import metrics as M
from src.model.network import build_model, ensure_upstream_on_path, num_parameters
from src.model.pipeline import TempoPFNForecaster
from src.reporting.encode import forecast_csv, series_csv
from src.reporting.figures import plot_forecast
from src.schemas.common import InferenceParams

EXP_DIR = Path("exp/demo")
IMAGE_DIR = Path("../docs/images")


def upstream_sine_batch(total_length: int, seed: int) -> np.ndarray:
    """The series the official quick-start script forecasts."""
    ensure_upstream_on_path()
    from src.synthetic_generation.generator_params import SineWaveGeneratorParams
    from src.synthetic_generation.sine_waves.sine_wave_generator_wrapper import SineWaveGeneratorWrapper

    params = SineWaveGeneratorParams(global_seed=seed, length=total_length)
    batch = SineWaveGeneratorWrapper(params).generate_batch(batch_size=1, seed=seed)
    return np.asarray(batch.values, dtype=np.float32).reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the pretrained model on the upstream demo data")
    parser.add_argument("--total_length", type=int, default=768)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    series = upstream_sine_batch(args.total_length, args.seed)
    history, truth = series[: -args.horizon], series[-args.horizon :]

    forecaster = TempoPFNForecaster(num_threads=args.threads)
    params = InferenceParams(horizon=args.horizon, context_length=None, frequency="H",
                             num_threads=args.threads)
    forecast = forecaster.forecast(history, params)
    array = forecast.as_array()
    median = np.asarray(forecast.median())

    model = build_model(num_threads=args.threads)
    summary = {
        "num_parameters": num_parameters(model),
        "quantiles": forecast.quantiles,
        "context_length": int(len(history)),
        "horizon": int(args.horizon),
        "seconds": forecaster.last_seconds,
        "mae": M.mae(truth, median),
        "mase_season1": M.mase(truth, median, history, 1),
        "wql": M.weighted_quantile_loss(truth, array, forecast.quantiles),
        "coverage_80": M.interval_coverage(truth, array, forecast.quantiles),
        "mae_naive_last": M.mae(truth, M.naive_last_value(history, args.horizon)),
    }

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "input_history.csv").write_text(series_csv(history), encoding="utf-8")
    (EXP_DIR / "input_truth.csv").write_text(series_csv(truth), encoding="utf-8")
    (EXP_DIR / "output_forecast.csv").write_text(forecast_csv(array, forecast.quantiles), encoding="utf-8")
    (EXP_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_forecast(
        history=history, forecast=array, quantiles=forecast.quantiles, truth=truth,
        title=f"Upstream sine demo: context {len(history)} -> horizon {args.horizon} (CPU)",
        ylabel="value", history_tail=256,
        output_path=IMAGE_DIR / "demo_sine.png",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
