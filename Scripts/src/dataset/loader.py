"""Fetching series and turning them into arrays. Knows nothing about the model."""
from __future__ import annotations

import io
import os
import urllib.request
from dataclasses import dataclass

import numpy as np

CACHE_DIR = os.environ.get("TSF_DATA_CACHE", "/tmp/tsf_data_cache")


@dataclass
class Series:
    """A univariate series with the labels needed to describe it in a report."""

    name: str
    values: np.ndarray
    frequency: str
    unit: str
    start: str
    season_length: int = 1

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=np.float32).reshape(-1)


def _download(url: str, filename: str) -> bytes:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, filename)
    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        with open(path, "wb") as handle:
            handle.write(data)
    with open(path, "rb") as handle:
        return handle.read()


def _read_csv(raw: bytes) -> list[dict[str, str]]:
    import csv

    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


GHCND_URL = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/{station}.csv"
TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
    "{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv"
)


def load_treasury_10y(years: tuple[int, ...] = (2022, 2023, 2024)) -> Series:
    """Daily 10-year US Treasury par yield (U.S. Department of the Treasury, public domain)."""
    from datetime import datetime

    rows = []
    for year in years:
        raw = _download(TREASURY_URL.format(year=year), f"treasury_{year}.csv")
        rows += [row for row in _read_csv(raw) if row.get("10 Yr")]
    rows.sort(key=lambda row: datetime.strptime(row["Date"], "%m/%d/%Y"))
    values = np.array([float(row["10 Yr"]) for row in rows], dtype=np.float32)
    start = datetime.strptime(rows[0]["Date"], "%m/%d/%Y").date().isoformat()
    return Series(
        name="US Treasury 10-year yield",
        values=values,
        frequency="D",
        unit="%",
        start=start,
        season_length=1,
    )


def load_seattle_mean_temperature(
    station: str = "USW00024233", first: str = "2020-01-01", last: str = "2025-12-31"
) -> Series:
    """Daily mean of TMAX and TMIN at Seattle-Tacoma airport (NOAA GHCN-Daily, U.S. Government work).

    The station file grows every day, so the window is pinned by date. Values are tenths of a
    degree in the source; a day without both readings is filled by linear interpolation.
    """
    raw = _download(GHCND_URL.format(station=station), f"ghcnd_{station}.csv")
    rows = [row for row in _read_csv(raw) if first <= row["DATE"] <= last]
    values = np.full(len(rows), np.nan, dtype=np.float32)
    for i, row in enumerate(rows):
        tmax, tmin = row["TMAX"].strip(), row["TMIN"].strip()
        if tmax and tmin:
            values[i] = (float(tmax) + float(tmin)) / 20.0
    missing = np.isnan(values)
    if missing.any():
        idx = np.arange(len(values))
        values[missing] = np.interp(idx[missing], idx[~missing], values[~missing])
    return Series(
        name="Seattle daily mean temperature",
        values=values,
        frequency="D",
        unit="degC",
        start=rows[0]["DATE"],
        season_length=365,
    )


def make_sine_series(length: int = 1024, period: float = 24.0, trend: float = 0.0, seed: int = 0) -> Series:
    """A synthetic series for smoke tests; the demo uses the upstream generator instead."""
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32)
    values = np.sin(2 * np.pi * t / period) + trend * t / max(period, 1.0)
    values = values + rng.normal(0.0, 0.02, size=length).astype(np.float32)
    return Series(
        name=f"synthetic sine (period={period:g})",
        values=values,
        frequency="H",
        unit="a.u.",
        start="2024-01-01T00:00:00",
        season_length=int(round(period)),
    )


def split_history_future(series: Series, horizon: int, context_length: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cut the tail off as ground truth and keep the requested amount of history."""
    if horizon >= len(series.values):
        raise ValueError(f"horizon {horizon} does not fit in a series of length {len(series.values)}")
    history = series.values[:-horizon]
    truth = series.values[-horizon:]
    if context_length is not None:
        if context_length > len(history):
            raise ValueError(f"context_length {context_length} exceeds available history {len(history)}")
        history = history[-context_length:]
    return history.copy(), truth.copy()
