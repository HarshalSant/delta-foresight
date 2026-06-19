from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from delta_foresight.core.exceptions import InvalidConfidenceError


@dataclass
class IntervalResult:
    """Holds point forecast + conformal prediction interval for one column."""
    column: str
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    confidence: float
    quantile_used: float     # the conformal quantile radius

    def to_dataframe(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        return pd.DataFrame({
            "ds": dates,
            f"{self.column}_forecast": self.point,
            f"{self.column}_lower_{int(self.confidence * 100)}": self.lower,
            f"{self.column}_upper_{int(self.confidence * 100)}": self.upper,
        })


class ConformalUncertainty:
    """
    Split Conformal Prediction for time-series forecasts.

    Guarantees that the true value falls within [lower, upper] with
    probability >= confidence under exchangeability — no distributional
    assumptions required.

    Algorithm (Venn-Abers / split-CP):
      1. Reserve a calibration set from historical data.
      2. Compute absolute residuals: r_i = |y_i - ŷ_i| on calibration set.
      3. For a new forecast ŷ, the interval is:
             [ŷ - q, ŷ + q]
         where q = (1 - alpha) quantile of calibration residuals,
         alpha = 1 - confidence.
    """

    def __init__(self):
        self._quantiles: Dict[str, float] = {}
        self._calibrated = False

    def calibrate(
        self,
        residuals: Dict[str, np.ndarray],
        confidence: float = 0.90,
    ) -> "ConformalUncertainty":
        if not 0 < confidence < 1:
            raise InvalidConfidenceError(confidence)

        alpha = 1.0 - confidence
        for col, res in residuals.items():
            if len(res) == 0:
                self._quantiles[col] = 0.0
                continue
            # Finite-sample correction: use ceil((n+1)(1-alpha))/n quantile
            n = len(res)
            level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
            self._quantiles[col] = float(np.quantile(np.abs(res), level))

        self._calibrated = True
        self._confidence = confidence
        return self

    def apply(
        self,
        point_forecasts: pd.DataFrame,
    ) -> Dict[str, IntervalResult]:
        """
        Given a DataFrame of point forecasts (columns = target col names, index or 'ds' column),
        return a dict of IntervalResult per column.
        """
        if not self._calibrated:
            raise RuntimeError("ConformalUncertainty must be calibrated before applying.")

        results: Dict[str, IntervalResult] = {}

        ds_col = "ds" if "ds" in point_forecasts.columns else point_forecasts.index.name
        if ds_col and ds_col in point_forecasts.columns:
            dates = pd.to_datetime(point_forecasts["ds"])
            data_cols = [c for c in point_forecasts.columns if c != "ds"]
        else:
            dates = point_forecasts.index
            data_cols = list(point_forecasts.columns)

        for col in data_cols:
            if col not in self._quantiles:
                continue
            point = point_forecasts[col].values.astype(float)
            q = self._quantiles[col]
            results[col] = IntervalResult(
                column=col,
                point=point,
                lower=point - q,
                upper=point + q,
                confidence=self._confidence,
                quantile_used=q,
            )

        return results

    def interval_width(self, column: str) -> float:
        return self._quantiles.get(column, 0.0) * 2

    @property
    def calibrated_columns(self):
        return list(self._quantiles.keys())
