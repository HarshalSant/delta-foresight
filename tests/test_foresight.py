import numpy as np
import pandas as pd
import pytest

from delta_foresight.core.exceptions import (
    ForecastHorizonError,
    ForesightNotFittedError,
    InsufficientHistoryError,
    InvalidConfidenceError,
)
from delta_foresight.foresight import DeltaForesight


def test_fit_and_predict_horizon(daily_df):
    df = DeltaForesight("mock_table", time_column="date")
    df.fit(df=daily_df)
    result = df.predict(horizon_days=14)
    assert len(result) == 14
    assert "ds" in result.columns


def test_predict_as_of(daily_df):
    df = DeltaForesight("mock_table", time_column="date")
    df.fit(df=daily_df)
    last_date = daily_df["date"].max()
    target = last_date + pd.Timedelta(days=7)
    result = df.predict(as_of=str(target.date()))
    assert len(result) == 7


def test_predict_without_fit_raises():
    df = DeltaForesight("mock_table", time_column="date")
    with pytest.raises(ForesightNotFittedError):
        df.predict(horizon_days=7)


def test_invalid_confidence_raises(daily_df):
    df = DeltaForesight("mock_table", time_column="date")
    df.fit(df=daily_df)
    with pytest.raises(InvalidConfidenceError):
        df.predict(horizon_days=7, confidence=1.5)


def test_horizon_too_large(daily_df):
    df = DeltaForesight("mock_table", time_column="date")
    df.fit(df=daily_df)
    with pytest.raises(ForecastHorizonError):
        df.predict(horizon_days=500)


def test_forecastable_columns(daily_df):
    df = DeltaForesight("mock_table", time_column="date")
    assert df.forecastable_columns == []
    df.fit(df=daily_df)
    assert len(df.forecastable_columns) == 3


def test_result_has_intervals(daily_df):
    df = DeltaForesight("mock_table", time_column="date")
    df.fit(df=daily_df)
    result = df.predict(horizon_days=7, confidence=0.90)
    for col in df.forecastable_columns:
        assert f"{col}_forecast" in result.columns
        assert f"{col}_lower_90" in result.columns
        assert f"{col}_upper_90" in result.columns
        assert f"{col}_interval_width" in result.columns


def test_lower_le_forecast_le_upper(daily_df):
    df = DeltaForesight("mock_table", time_column="date")
    df.fit(df=daily_df)
    result = df.predict(horizon_days=14, confidence=0.90)
    for col in df.forecastable_columns:
        assert (result[f"{col}_lower_90"] <= result[f"{col}_forecast"]).all()
        assert (result[f"{col}_forecast"] <= result[f"{col}_upper_90"]).all()


def test_evaluate(daily_df):
    n = len(daily_df)
    train = daily_df.iloc[:90].copy()
    test = daily_df.iloc[90:].copy()
    df = DeltaForesight("mock_table", time_column="date")
    df.fit(df=train)
    df.predict(horizon_days=len(test), confidence=0.90)
    metrics = df.evaluate(test)
    assert "mae" in metrics.columns
    assert "mape_pct" in metrics.columns
    assert len(metrics) > 0


def test_repr(daily_df):
    df = DeltaForesight("mock_table", time_column="date")
    assert "not fitted" in repr(df)
    df.fit(df=daily_df)
    assert "fitted" in repr(df)


def test_target_columns_subset(daily_df):
    df = DeltaForesight(
        "mock_table", time_column="date", target_columns=["revenue"]
    )
    df.fit(df=daily_df)
    assert df.forecastable_columns == ["revenue"]
    result = df.predict(horizon_days=7)
    assert "revenue_forecast" in result.columns
    assert "order_count_forecast" not in result.columns


def test_materialize_to_parquet(daily_df, tmp_path):
    df = DeltaForesight("mock_table", time_column="date")
    df.fit(df=daily_df)
    df.predict(horizon_days=7)
    output = str(tmp_path / "forecast_output")
    materialized = df.materialize(output)
    assert "ds" in materialized.columns or "source_table" in materialized.columns
