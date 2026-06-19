import numpy as np
import pandas as pd
import pytest

from delta_foresight.core.exceptions import ForesightNotFittedError
from delta_foresight.engine.fingerprint import extract_fingerprint
from delta_foresight.engine.forecaster import EnsembleForecaster


def test_fit_and_predict(daily_df):
    fp = extract_fingerprint(daily_df, time_column="date")
    forecaster = EnsembleForecaster()
    forecaster.fit(daily_df, fp)
    result = forecaster.predict(horizon=14)
    assert len(result) == 14
    for col in fp.forecastable_columns:
        assert col in result.columns


def test_predict_before_fit_raises():
    forecaster = EnsembleForecaster()
    with pytest.raises(ForesightNotFittedError):
        forecaster.predict(horizon=7)


def test_predict_single_column():
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=100, freq="D"),
        "value": np.random.rand(100) * 100 + 500,
    })
    fp = extract_fingerprint(df, time_column="date", target_columns=["value"])
    forecaster = EnsembleForecaster()
    forecaster.fit(df, fp)
    result = forecaster.predict(horizon=30)
    assert "value" in result.columns
    assert len(result) == 30


def test_forecast_values_are_numeric(daily_df):
    fp = extract_fingerprint(daily_df, time_column="date")
    forecaster = EnsembleForecaster()
    forecaster.fit(daily_df, fp)
    result = forecaster.predict(horizon=7)
    for col in fp.forecastable_columns:
        assert result[col].dtype in [np.float64, np.float32, float]
        assert not result[col].isna().any()


def test_calibration_residuals_shape(daily_df):
    n = len(daily_df)
    train = daily_df.iloc[: n - 20]
    calib = daily_df.iloc[n - 20 :]
    fp = extract_fingerprint(train, time_column="date")
    forecaster = EnsembleForecaster()
    forecaster.fit(train, fp)
    residuals = forecaster.calibration_residuals(calib)
    for col in fp.forecastable_columns:
        assert col in residuals
        assert len(residuals[col]) > 0
        assert all(r >= 0 for r in residuals[col])


def test_ensemble_uses_weights():
    weights = [0.5, 0.3, 0.2]
    forecaster = EnsembleForecaster(weights=weights)
    assert forecaster._weights == weights
