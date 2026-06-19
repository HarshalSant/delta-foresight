import numpy as np
import pandas as pd
import pytest

from delta_foresight.core.exceptions import InsufficientHistoryError, NoForecastableColumnsError
from delta_foresight.engine.fingerprint import extract_fingerprint


def test_extract_basic(daily_df):
    fp = extract_fingerprint(daily_df, time_column="date")
    assert fp.freq == "D"
    assert fp.history_rows == len(daily_df)
    assert len(fp.forecastable_columns) == 3
    assert "revenue" in fp.forecastable_columns


def test_extract_specific_columns(daily_df):
    fp = extract_fingerprint(daily_df, time_column="date", target_columns=["revenue"])
    assert fp.forecastable_columns == ["revenue"]


def test_detects_trend(daily_df):
    fp = extract_fingerprint(daily_df, time_column="date")
    for col in fp.forecastable_columns:
        assert fp.columns[col].trend_slope is not None
        assert 0.0 <= fp.columns[col].trend_strength <= 1.0


def test_insufficient_history():
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=10, freq="D"),
        "value": range(10),
    })
    with pytest.raises(InsufficientHistoryError):
        extract_fingerprint(df, time_column="date", min_history=30)


def test_no_forecastable_columns():
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=50, freq="D"),
        "label": ["a"] * 50,
    })
    with pytest.raises(NoForecastableColumnsError):
        extract_fingerprint(df, time_column="date")


def test_missing_time_column(daily_df):
    with pytest.raises(ValueError, match="Time column"):
        extract_fingerprint(daily_df, time_column="nonexistent")


def test_seasonality_detected(daily_df):
    fp = extract_fingerprint(daily_df, time_column="date")
    for col in fp.forecastable_columns:
        assert fp.columns[col].seasonality_period >= 1


def test_null_rate_computed():
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=50, freq="D"),
        "value": [float(i) if i % 5 != 0 else None for i in range(50)],
    })
    fp = extract_fingerprint(df, time_column="date", min_history=30)
    if "value" in fp.columns:
        assert abs(fp.columns["value"].null_rate - 0.2) < 0.05


def test_hourly_freq(hourly_df):
    fp = extract_fingerprint(hourly_df, time_column="ts", min_history=30)
    assert fp.freq == "H"
