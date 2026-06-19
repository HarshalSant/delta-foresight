import numpy as np
import pandas as pd
import pytest

from delta_foresight.core.exceptions import InvalidConfidenceError
from delta_foresight.engine.uncertainty import ConformalUncertainty


def _make_intervals(cols=None, n=30):
    cols = cols or ["revenue", "order_count"]
    residuals = {col: np.abs(np.random.normal(0, 50, 20)) for col in cols}
    point_data = {col: np.random.rand(n) * 1000 + 500 for col in cols}
    point_data["ds"] = pd.date_range("2026-01-01", periods=n, freq="D")
    return residuals, pd.DataFrame(point_data)


def test_calibrate_and_apply():
    residuals, point_df = _make_intervals()
    cu = ConformalUncertainty()
    cu.calibrate(residuals, confidence=0.90)
    results = cu.apply(point_df)

    for col in ["revenue", "order_count"]:
        assert col in results
        assert len(results[col].lower) == 30
        assert len(results[col].upper) == 30
        assert all(results[col].lower <= results[col].upper)


def test_intervals_contain_point():
    residuals, point_df = _make_intervals(cols=["v"])
    cu = ConformalUncertainty()
    cu.calibrate(residuals, confidence=0.90)
    result = cu.apply(point_df)
    iv = result["v"]
    assert all(iv.lower <= iv.point)
    assert all(iv.upper >= iv.point)


def test_higher_confidence_wider_intervals():
    residuals, point_df = _make_intervals(cols=["v"])
    cu80 = ConformalUncertainty().calibrate(residuals, confidence=0.80)
    cu99 = ConformalUncertainty().calibrate(residuals, confidence=0.99)
    w80 = cu80.interval_width("v")
    w99 = cu99.interval_width("v")
    assert w99 >= w80


def test_invalid_confidence():
    cu = ConformalUncertainty()
    with pytest.raises(InvalidConfidenceError):
        cu.calibrate({"v": np.array([1.0, 2.0])}, confidence=1.5)
    with pytest.raises(InvalidConfidenceError):
        cu.calibrate({"v": np.array([1.0, 2.0])}, confidence=0.0)


def test_not_calibrated_raises():
    cu = ConformalUncertainty()
    with pytest.raises(RuntimeError, match="calibrated"):
        cu.apply(pd.DataFrame({"ds": [], "v": []}))


def test_to_dataframe():
    residuals = {"sales": np.abs(np.random.normal(0, 30, 15))}
    point_data = pd.DataFrame({
        "ds": pd.date_range("2026-01-01", periods=10, freq="D"),
        "sales": np.random.rand(10) * 500,
    })
    cu = ConformalUncertainty().calibrate(residuals, confidence=0.90)
    result = cu.apply(point_data)
    df = result["sales"].to_dataframe(pd.DatetimeIndex(point_data["ds"]))
    assert "sales_forecast" in df.columns
    assert "sales_lower_90" in df.columns
    assert "sales_upper_90" in df.columns


def test_empty_residuals_gives_zero_width():
    cu = ConformalUncertainty()
    cu.calibrate({"v": np.array([])}, confidence=0.90)
    assert cu.interval_width("v") == 0.0
