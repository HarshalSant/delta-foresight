from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from delta_foresight.core.exceptions import ForesightNotFittedError
from delta_foresight.engine.fingerprint import TemporalFingerprint


class EnsembleForecaster:
    """
    Ensemble time-series forecaster using StatsForecast's AutoARIMA,
    AutoETS, and AutoTheta models combined with equal-weight averaging.
    Falls back to a trend-extrapolation model when statsforecast is absent.
    """

    def __init__(
        self,
        weights: Optional[List[float]] = None,
        n_jobs: int = -1,
    ):
        self._weights = weights or [0.34, 0.33, 0.33]
        self._n_jobs = n_jobs
        self._fitted = False
        self._models: Optional[object] = None   # StatsForecast instance
        self._fallback_params: Dict[str, dict] = {}
        self._fingerprint: Optional[TemporalFingerprint] = None
        self._train_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame, fingerprint: TemporalFingerprint) -> "EnsembleForecaster":
        self._fingerprint = fingerprint
        self._train_df = df.copy()
        cols = fingerprint.forecastable_columns

        try:
            self._fit_statsforecast(df, fingerprint, cols)
        except ImportError:
            self._fit_fallback(df, fingerprint, cols)

        self._fitted = True
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        """Return point forecasts for each forecastable column."""
        if not self._fitted:
            raise ForesightNotFittedError()

        if self._models is not None:
            return self._predict_statsforecast(horizon)
        return self._predict_fallback(horizon)

    def calibration_residuals(self, calib_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Compute absolute residuals on a calibration set.
        Used by the uncertainty module for conformal prediction.
        """
        if not self._fitted:
            raise ForesightNotFittedError()

        fp = self._fingerprint
        residuals: Dict[str, np.ndarray] = {}

        if self._models is not None:
            # Re-fit on train only, predict calibration horizon
            train_end = self._train_df[fp.time_column].max()
            calib_start = calib_df[fp.time_column].min()
            horizon = max(1, int(
                (calib_df[fp.time_column].max() - calib_df[fp.time_column].min()).days + 1
            ))
            preds = self.predict(horizon)
            preds_indexed = preds.set_index("ds")

            for col in fp.forecastable_columns:
                if col not in calib_df.columns:
                    continue
                actuals = (
                    calib_df.set_index(fp.time_column)[col]
                    .reindex(preds_indexed.index)
                    .dropna()
                )
                preds_col = preds_indexed.loc[actuals.index, col] if col in preds_indexed else None
                if preds_col is None or len(preds_col) == 0:
                    residuals[col] = np.array([0.0])
                    continue
                residuals[col] = np.abs(actuals.values - preds_col.values)
        else:
            for col in fp.forecastable_columns:
                if col not in calib_df.columns:
                    continue
                params = self._fallback_params.get(col, {})
                preds = self._fallback_predict_col(col, params, len(calib_df))
                actuals = calib_df[col].values[: len(preds)]
                residuals[col] = np.abs(actuals - preds)

        return residuals

    # ------------------------------------------------------------------
    # StatsForecast path
    # ------------------------------------------------------------------

    def _fit_statsforecast(
        self,
        df: pd.DataFrame,
        fp: TemporalFingerprint,
        cols: List[str],
    ) -> None:
        from statsforecast import StatsForecast
        from statsforecast.models import AutoARIMA, AutoETS, AutoTheta

        season_length = max(2, fp.columns[cols[0]].seasonality_period if cols else 1)
        models = [
            AutoARIMA(season_length=season_length),
            AutoETS(season_length=season_length),
            AutoTheta(season_length=season_length),
        ]

        long_df = self._to_long(df, fp.time_column, cols)
        sf = StatsForecast(models=models, freq=fp.freq, n_jobs=self._n_jobs)
        sf.fit(long_df)
        self._models = sf
        self._sf_cols = cols

    def _predict_statsforecast(self, horizon: int) -> pd.DataFrame:
        raw = self._models.predict(h=horizon)

        model_cols = ["AutoARIMA", "AutoETS", "AutoTheta"]
        available = [c for c in model_cols if c in raw.columns]

        raw["point_forecast"] = raw[available].mean(axis=1)
        result_frames = []

        for uid, grp in raw.groupby("unique_id"):
            frame = grp[["ds", "point_forecast"]].rename(columns={"point_forecast": uid})
            result_frames.append(frame.set_index("ds"))

        if not result_frames:
            return pd.DataFrame()

        combined = result_frames[0]
        for f in result_frames[1:]:
            combined = combined.join(f, how="outer")

        return combined.reset_index().rename(columns={"index": "ds"})

    # ------------------------------------------------------------------
    # Fallback: trend + seasonal naive
    # ------------------------------------------------------------------

    def _fit_fallback(
        self,
        df: pd.DataFrame,
        fp: TemporalFingerprint,
        cols: List[str],
    ) -> None:
        for col in cols:
            series = df[col].dropna().values.astype(float)
            n = len(series)
            x = np.arange(n, dtype=float)
            coeffs = np.polyfit(x, series, 1)
            self._fallback_params[col] = {
                "slope": coeffs[0],
                "intercept": coeffs[1],
                "last_n": n,
                "values": series,
                "period": fp.columns[col].seasonality_period,
            }

    def _predict_fallback(self, horizon: int) -> pd.DataFrame:
        fp = self._fingerprint
        last_date = self._train_df[fp.time_column].max()
        freq_map = {"D": "D", "H": "h", "W": "W", "M": "MS"}
        future_dates = pd.date_range(
            start=last_date + pd.tseries.frequencies.to_offset(freq_map.get(fp.freq, "D")),
            periods=horizon,
            freq=freq_map.get(fp.freq, "D"),
        )

        result = pd.DataFrame({"ds": future_dates})
        for col, params in self._fallback_params.items():
            preds = self._fallback_predict_col(col, params, horizon)
            result[col] = preds
        return result

    def _fallback_predict_col(self, col: str, params: dict, horizon: int) -> np.ndarray:
        slope = params["slope"]
        intercept = params["intercept"]
        last_n = params["last_n"]
        values = params["values"]
        period = params["period"]

        x_future = np.arange(last_n, last_n + horizon, dtype=float)
        trend = slope * x_future + intercept

        # Seasonal correction: use last full cycle if available
        if period > 1 and len(values) >= period:
            seasonal = np.array([
                values[-(period - (i % period))] - (slope * (last_n - period + (i % period)) + intercept)
                for i in range(horizon)
            ])
            trend += seasonal

        return trend

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_long(df: pd.DataFrame, time_col: str, cols: List[str]) -> pd.DataFrame:
        frames = []
        for col in cols:
            sub = df[[time_col, col]].dropna().rename(columns={time_col: "ds", col: "y"})
            sub["unique_id"] = col
            frames.append(sub)
        result = pd.concat(frames, ignore_index=True)
        result["ds"] = pd.to_datetime(result["ds"])
        return result[["unique_id", "ds", "y"]]
