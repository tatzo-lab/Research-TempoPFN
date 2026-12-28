"""Article section "動作実験 / 気温と国債利回り": a strongly seasonal public series, and a daily yield.

Both are fetched at run time from U.S. Government sources (NOAA GHCN-Daily and the U.S.
Department of the Treasury); nothing is committed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.dataset.loader import load_seattle_mean_temperature, load_treasury_10y, split_history_future
from src.evaluation.evaluator import measure, rolling_evaluation
from src.model.pipeline import TempoPFNForecaster
from src.reporting.encode import forecast_csv, series_csv
from src.reporting.figures import plot_forecast
from src.reporting.tables import write_table
from src.schemas.common import InferenceParams
from src.schemas.experiment import RunConfig

EXP_DIR = Path("exp/real_data")
IMAGE_DIR = Path("../docs/images")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot forecasts on real series")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--temperature_context", type=int, default=1024)
    parser.add_argument("--temperature_horizon", type=int, default=90)
    parser.add_argument("--yield_context", type=int, default=256)
    parser.add_argument("--yield_horizon", type=int, default=64)
    parser.add_argument("--rolling_horizon", type=int, default=20)
    parser.add_argument("--rolling_origins", type=int, default=40)
    parser.add_argument("--rolling_stride", type=int, default=5)
    args = parser.parse_args()

    forecaster = TempoPFNForecaster(num_threads=args.threads)
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    cases = [
        ("temperature", load_seattle_mean_temperature(), args.temperature_context, args.temperature_horizon),
        ("yield", load_treasury_10y(), args.yield_context, args.yield_horizon),
    ]

    rows: list[list[object]] = []
    records = {}
    for key, series, context, horizon in cases:
        history, truth = split_history_future(series, horizon=horizon, context_length=context)
        config = RunConfig(
            name=key,
            params=InferenceParams(horizon=horizon, context_length=context,
                                   frequency=series.frequency, num_threads=args.threads),
            repeats=args.repeats,
            warmup=0,
        )
        result = measure(forecaster, history, config, truth=truth, season_length=series.season_length)
        scores = result.metrics
        rows.append([
            series.name, f"{context}/{horizon}", series.season_length,
            round(scores["mae"], 3), round(scores["mase"], 3),
            round(scores["mase_seasonal_naive"], 3), round(scores["mase_naive_last"], 3),
            round(scores["wql"], 4), round(scores["coverage_80"], 3),
            round(result.seconds, 1),
        ])
        records[key] = {
            "series": series.name, "unit": series.unit, "start": series.start,
            "length": int(len(series.values)), "context": context, "horizon": horizon,
            "season_length": series.season_length, "metrics": scores,
            "seconds": result.seconds, "peak_rss_mb": result.peak_rss_mb,
        }
        array = result.forecast.as_array()
        (EXP_DIR / f"{key}_input.csv").write_text(series_csv(history), encoding="utf-8")
        (EXP_DIR / f"{key}_truth.csv").write_text(series_csv(truth), encoding="utf-8")
        (EXP_DIR / f"{key}_output.csv").write_text(
            forecast_csv(array, result.forecast.quantiles), encoding="utf-8")
        plot_forecast(
            history=history, forecast=array, quantiles=result.forecast.quantiles, truth=truth,
            title=f"{series.name}: context {context} -> horizon {horizon} (zero-shot, CPU)",
            ylabel=series.unit, history_tail=min(365, context),
            output_path=IMAGE_DIR / f"real_{key}.png",
        )
        print(f"{key}: MASE={scores['mase']:.3f} "
              f"(seasonal naive {scores['mase_seasonal_naive']:.3f}, "
              f"last value {scores['mase_naive_last']:.3f})  "
              f"WQL={scores['wql']:.4f}  coverage80={scores['coverage_80']:.3f}  "
              f"{result.seconds:.1f}s")

    rolling_rows: list[list[object]] = []
    for key, series, context, _ in cases:
        summary = rolling_evaluation(
            forecaster=forecaster,
            values=series.values,
            params_factory=lambda: InferenceParams(
                horizon=args.rolling_horizon, context_length=context,
                frequency=series.frequency, num_threads=args.threads),
            context=context,
            horizon=args.rolling_horizon,
            n_origins=args.rolling_origins,
            stride=args.rolling_stride,
            season_length=series.season_length,
        )
        rolling_rows.append([
            series.name, int(summary["n_windows"]), args.rolling_horizon,
            round(summary["mase"], 3), round(summary["mase_naive_last"], 3),
            round(summary["wql"], 4), round(summary["coverage_80"], 3),
            round(summary["directional_accuracy"], 3),
        ])
        records[key]["rolling"] = summary
        print(f"{key} rolling: windows={int(summary['n_windows'])} "
              f"MASE={summary['mase']:.3f} (last value {summary['mase_naive_last']:.3f}) "
              f"coverage80={summary['coverage_80']:.3f} "
              f"direction={summary['directional_accuracy']:.3f}")

    rolling_table = write_table(
        EXP_DIR / "rolling.md",
        ["series", "windows", "horizon", "MASE", "MASE last value", "WQL",
         "80% coverage", "directional accuracy"],
        rolling_rows,
    )

    table = write_table(
        EXP_DIR / "accuracy.md",
        ["series", "context/horizon", "season", "MAE", "MASE", "MASE seasonal naive",
         "MASE last value", "WQL", "80% coverage", "seconds"],
        rows,
    )
    (EXP_DIR / "records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print()
    print(table)
    print()
    print(rolling_table)


if __name__ == "__main__":
    main()
