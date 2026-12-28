"""Article sections "メモリ" and "推論速度": speed and memory against context length, on CPU.

The representative condition's input and output are written out from the same
generation path as the sweep, so the article's figure matches the table.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from src.dataset.loader import make_sine_series, split_history_future
from src.evaluation.evaluator import measure
from src.model.network import build_model, num_parameters
from src.model.pipeline import TempoPFNForecaster
from src.reporting.encode import forecast_csv, series_csv
from src.reporting.figures import plot_forecast, plot_scaling
from src.reporting.tables import write_table
from src.schemas.common import InferenceParams
from src.schemas.experiment import RunConfig

EXP_DIR = Path("exp/benchmark")
IMAGE_DIR = Path("../docs/images")
DEFAULT_CONTEXTS = [128, 256, 512, 1024, 2048]


def environment_rows(model) -> list[list[object]]:
    import importlib.metadata as md

    def version(package: str) -> str:
        try:
            return md.version(package)
        except Exception:
            return "n/a"

    return [
        ["OS", platform.platform()],
        ["Python", platform.python_version()],
        ["torch", version("torch")],
        ["flash-linear-attention", version("flash-linear-attention")],
        ["numpy", version("numpy")],
        ["torch threads", str(torch.get_num_threads())],
        ["CUDA available", str(torch.cuda.is_available())],
        ["model parameters", f"{num_parameters(model) / 1e6:.2f}M"],
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure CPU inference cost")
    parser.add_argument("--contexts", type=int, nargs="+", default=DEFAULT_CONTEXTS)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--representative", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    forecaster = TempoPFNForecaster(num_threads=args.threads)
    model = build_model(num_threads=args.threads)
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[list[object]] = []
    seconds: list[float] = []
    peaks: list[float] = []
    records = []
    for context in args.contexts:
        series = make_sine_series(length=context + args.horizon, period=24.0, trend=0.05, seed=0)
        history, truth = split_history_future(series, horizon=args.horizon, context_length=context)
        config = RunConfig(
            name=f"context{context}",
            params=InferenceParams(horizon=args.horizon, context_length=context,
                                   frequency=series.frequency, num_threads=args.threads),
            repeats=args.repeats,
            warmup=args.warmup,
        )
        result = measure(forecaster, history, config, truth=truth, season_length=series.season_length)
        spread = max(result.seconds_all) - min(result.seconds_all)
        rows.append([
            context, args.horizon, round(result.seconds, 2), round(spread, 2),
            round(result.peak_rss_mb, 0), round(result.metrics["mase"], 3),
        ])
        seconds.append(result.seconds)
        peaks.append(result.peak_rss_mb)
        records.append({
            "context": context, "horizon": args.horizon, "seconds_median": result.seconds,
            "seconds_all": result.seconds_all, "peak_rss_mb": result.peak_rss_mb,
            "metrics": result.metrics,
        })
        print(f"context={context:5d}  median={result.seconds:7.2f}s  "
              f"spread={spread:5.2f}s  peakRSS={result.peak_rss_mb:6.0f}MB  "
              f"MASE={result.metrics['mase']:.3f}")

        if context == args.representative:
            array = result.forecast.as_array()
            (EXP_DIR / "representative_input.csv").write_text(series_csv(history), encoding="utf-8")
            (EXP_DIR / "representative_truth.csv").write_text(series_csv(truth), encoding="utf-8")
            (EXP_DIR / "representative_output.csv").write_text(
                forecast_csv(array, result.forecast.quantiles), encoding="utf-8")
            plot_forecast(
                history=history, forecast=array, quantiles=result.forecast.quantiles, truth=truth,
                title=f"Benchmark input and output (context {context}, horizon {args.horizon})",
                ylabel="value", history_tail=256,
                output_path=IMAGE_DIR / "benchmark_representative.png",
            )

    table = write_table(EXP_DIR / "cost.md",
                        ["context", "horizon", "median s", "spread s", "peak RSS MB", "MASE"], rows)
    env_table = write_table(EXP_DIR / "environment.md", ["item", "value"], environment_rows(model))
    plot_scaling(list(args.contexts), seconds, peaks, output_path=IMAGE_DIR / "benchmark_scaling.png")
    (EXP_DIR / "records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print()
    print(env_table)
    print()
    print(table)


if __name__ == "__main__":
    main()
