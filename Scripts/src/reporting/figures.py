"""Figures for the article. Depends on nothing else in this project."""
from __future__ import annotations

from pathlib import Path

import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib").setLevel(logging.WARNING)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BAND_COLOR = "#8ecae6"
MEDIAN_COLOR = "#d62828"
TRUTH_COLOR = "#2a2a2a"
HISTORY_COLOR = "#6b6b6b"


def plot_forecast(
    history: np.ndarray,
    forecast: np.ndarray,
    quantiles: list[float],
    truth: np.ndarray | None = None,
    title: str = "",
    ylabel: str = "",
    history_tail: int = 200,
    output_path: str | Path | None = None,
):
    """Input (history, and truth when known) and output (quantile forecast) in one axes."""
    history = np.asarray(history, dtype=np.float64)
    forecast = np.asarray(forecast, dtype=np.float64)
    tail = history[-history_tail:]
    x_history = np.arange(-len(tail), 0)
    x_future = np.arange(0, forecast.shape[0])

    i_low = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.1))
    i_high = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.9))
    i_mid = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.5))

    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=130)
    ax.plot(x_history, tail, color=HISTORY_COLOR, lw=1.2, label="input (history)")
    ax.fill_between(x_future, forecast[:, i_low], forecast[:, i_high],
                    color=BAND_COLOR, alpha=0.55, label="output 10-90% band")
    ax.plot(x_future, forecast[:, i_mid], color=MEDIAN_COLOR, lw=1.6, label="output median")
    if truth is not None:
        ax.plot(x_future, np.asarray(truth, dtype=np.float64), color=TRUTH_COLOR, lw=1.2,
                ls="--", label="ground truth")
    ax.axvline(0.0, color="#aaaaaa", lw=0.8)
    ax.set_xlabel("steps relative to the forecast start")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_scaling(context_lengths: list[int], seconds: list[float], peak_rss: list[float],
                 output_path: str | Path | None = None):
    """Wall-clock time and peak resident memory against context length."""
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=130)
    ax.plot(context_lengths, seconds, marker="o", color=MEDIAN_COLOR, label="median wall time")
    ax.set_xlabel("context length (steps)")
    ax.set_ylabel("seconds")
    ax.grid(alpha=0.25, lw=0.5)
    ax2 = ax.twinx()
    ax2.plot(context_lengths, peak_rss, marker="s", color="#3a86ff", label="peak RSS")
    ax2.set_ylabel("peak RSS (MB)")
    # start the memory axis at zero: the point is that it barely moves
    ax2.set_ylim(0, max(peak_rss) * 1.4)
    ax.set_ylim(0, max(seconds) * 1.2)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper left", fontsize=8)
    ax.set_title("CPU inference cost vs context length (horizon fixed)", fontsize=11)
    fig.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
    plt.close(fig)
    return output_path
