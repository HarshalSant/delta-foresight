from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_daily_df(
    n_days: int = 120,
    cols: list[str] | None = None,
    seed: int = 42,
    start: str = "2025-01-01",
) -> pd.DataFrame:
    """Generate synthetic daily time-series DataFrame with trend + seasonality."""
    rng = np.random.default_rng(seed)
    cols = cols or ["revenue", "order_count", "avg_order_value"]
    dates = pd.date_range(start=start, periods=n_days, freq="D")

    t = np.arange(n_days)
    data = {"date": dates}
    for i, col in enumerate(cols):
        trend = (i + 1) * 0.5 * t
        seasonality = 50 * np.sin(2 * np.pi * t / 7) + 30 * np.sin(2 * np.pi * t / 30)
        noise = rng.normal(0, 20, n_days)
        base = 1000 + (i * 200)
        data[col] = np.clip(base + trend + seasonality + noise, 0, None)

    return pd.DataFrame(data)


@pytest.fixture
def daily_df():
    return make_daily_df()


@pytest.fixture
def small_df():
    return make_daily_df(n_days=50, cols=["revenue"])


@pytest.fixture
def hourly_df():
    rng = np.random.default_rng(0)
    n = 200
    dates = pd.date_range("2025-01-01", periods=n, freq="h")
    vals = 500 + 50 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 10, n)
    return pd.DataFrame({"ts": dates, "value": np.clip(vals, 0, None)})
