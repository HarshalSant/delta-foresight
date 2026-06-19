from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from delta_foresight.core.config import get_config
from delta_foresight.core.exceptions import (
    ForecastHorizonError,
    ForesightNotFittedError,
    InvalidConfidenceError,
)
from delta_foresight.engine.fingerprint import TemporalFingerprint, extract_fingerprint
from delta_foresight.engine.forecaster import EnsembleForecaster
from delta_foresight.engine.materializer import ForecastMaterializer
from delta_foresight.engine.uncertainty import ConformalUncertainty, IntervalResult
from delta_foresight.integrations.delta_reader import DeltaReader
from delta_foresight.integrations.mlflow_tracker import ForesightMLflowTracker


class DeltaForesight:
    """
    Query your Delta table's future the same way you query its past.

    Delta Lake gave us time travel BACKWARD with ``TIMESTAMP AS OF``.
    DeltaForesight adds time travel FORWARD — probabilistic future states
    grounded in your table's own historical DNA.

    Quick start::

        from delta_foresight import DeltaForesight

        df = DeltaForesight(
            table="catalog.schema.daily_sales",
            time_column="sale_date",
            target_columns=["revenue", "order_count"],
        )

        result = df.fit().predict(as_of="2026-09-01", confidence=0.90)
        print(result)

        # Materialize back to Delta
        df.materialize("delta_foresight.daily_sales_forecast")

    Inside Databricks, pass your SparkSession::

        df = DeltaForesight("catalog.schema.sales", spark=spark)
    """

    def __init__(
        self,
        table: str,
        time_column: str = "date",
        target_columns: Optional[List[str]] = None,
        spark=None,
        mlflow_tracking: bool = True,
    ):
        cfg = get_config()
        self.table = table
        self.time_column = time_column
        self.target_columns = target_columns

        self._reader = DeltaReader(spark=spark)
        self._spark = spark
        self._tracker = ForesightMLflowTracker(cfg.mlflow_experiment) if mlflow_tracking else None
        self._materializer = ForecastMaterializer()

        self._fingerprint: Optional[TemporalFingerprint] = None
        self._forecaster: Optional[EnsembleForecaster] = None
        self._uncertainty: Optional[ConformalUncertainty] = None
        self._last_forecast: Optional[pd.DataFrame] = None
        self._last_intervals: Optional[Dict[str, IntervalResult]] = None
        self._data_end: Optional[pd.Timestamp] = None
        self._fitted = False

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(
        self,
        df: Optional[pd.DataFrame] = None,
        history_days: int = 365,
    ) -> "DeltaForesight":
        """
        Analyse the table's historical data and fit the ensemble forecast models.

        Parameters
        ----------
        df:
            Optional pre-loaded DataFrame. If None, reads directly from ``self.table``.
        history_days:
            How many days of history to load (when reading from Delta).
        """
        cfg = get_config()

        if df is None:
            df = self._reader.read(
                self.table,
                columns=([self.time_column] + (self.target_columns or [])) or None,
            )

        df[self.time_column] = pd.to_datetime(df[self.time_column])

        if history_days:
            cutoff = df[self.time_column].max() - pd.Timedelta(days=history_days)
            df = df[df[self.time_column] >= cutoff].copy()

        self._data_end = df[self.time_column].max()

        # Split train / calibration
        n = len(df)
        calib_size = max(5, math.floor(n * cfg.calibration_fraction))
        train_df = df.iloc[: n - calib_size].copy()
        calib_df = df.iloc[n - calib_size :].copy()

        # Extract temporal DNA
        self._fingerprint = extract_fingerprint(
            train_df,
            time_column=self.time_column,
            target_columns=self.target_columns,
            min_history=cfg.min_history,
        )

        # Fit ensemble
        self._forecaster = EnsembleForecaster(
            weights=cfg.ensemble_weights,
        )
        self._forecaster.fit(train_df, self._fingerprint)

        # Calibrate conformal uncertainty
        residuals = self._forecaster.calibration_residuals(calib_df)
        self._uncertainty = ConformalUncertainty()
        self._uncertainty.calibrate(residuals, confidence=cfg.default_confidence)

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------

    def predict(
        self,
        as_of: Optional[str] = None,
        horizon_days: Optional[int] = None,
        confidence: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Forecast the table's future state.

        Parameters
        ----------
        as_of:
            Target future date (ISO format). Either ``as_of`` or ``horizon_days`` required.
        horizon_days:
            Number of days to forecast ahead. Alternative to ``as_of``.
        confidence:
            Prediction interval coverage probability (0–1). Defaults to config value.

        Returns
        -------
        pd.DataFrame with columns:
            ds, {col}_forecast, {col}_lower_{pct}, {col}_upper_{pct}, {col}_interval_width,
            source_table, generated_at, confidence, model
        """
        if not self._fitted:
            raise ForesightNotFittedError()

        cfg = get_config()
        confidence = confidence if confidence is not None else cfg.default_confidence
        if not 0 < confidence < 1:
            raise InvalidConfidenceError(confidence)

        horizon = self._resolve_horizon(as_of, horizon_days)
        if horizon > cfg.max_horizon_days:
            raise ForecastHorizonError(horizon, cfg.max_horizon_days)

        # Re-calibrate with requested confidence if different
        if abs(confidence - self._uncertainty._confidence) > 1e-4:
            residuals = self._forecaster.calibration_residuals(pd.DataFrame())
            self._uncertainty.calibrate(residuals, confidence=confidence)

        point_forecasts = self._forecaster.predict(horizon)
        intervals = self._uncertainty.apply(point_forecasts)

        result = self._materializer._build_output_df(
            intervals, self.table, datetime.now(timezone.utc)
        )
        result["ds"] = self._generate_future_dates(horizon)

        # Rebuild with correct dates
        for col, iv in intervals.items():
            conf_pct = int(confidence * 100)
            result[f"{col}_forecast"] = iv.point
            result[f"{col}_lower_{conf_pct}"] = iv.lower
            result[f"{col}_upper_{conf_pct}"] = iv.upper
            result[f"{col}_interval_width"] = iv.upper - iv.lower

        self._last_forecast = result
        self._last_intervals = intervals

        if self._tracker:
            self._tracker.start_run(self.table, horizon, confidence)
            self._tracker.log_fingerprint({
                "freq": self._fingerprint.freq,
                "history_rows": self._fingerprint.history_rows,
                "forecastable_columns": ",".join(self._fingerprint.forecastable_columns),
            })
            self._tracker.log_forecast_metrics(intervals)

        return result

    # ------------------------------------------------------------------
    # materialize
    # ------------------------------------------------------------------

    def materialize(
        self,
        output_path: str,
        overwrite: bool = True,
    ) -> pd.DataFrame:
        """
        Write the last forecast to a Delta table (or Parquet fallback).

        Must call ``.predict()`` first.
        """
        if self._last_intervals is None:
            raise ForesightNotFittedError()

        df = self._materializer.materialize(
            self._last_intervals,
            output_path=output_path,
            source_table=self.table,
            overwrite=overwrite,
            spark=self._spark,
        )
        df["ds"] = self._last_forecast["ds"].values

        if self._tracker:
            self._tracker.end_run(output_path)

        return df

    # ------------------------------------------------------------------
    # evaluate
    # ------------------------------------------------------------------

    def evaluate(self, actuals: pd.DataFrame) -> pd.DataFrame:
        """
        Compare forecast vs actuals. Returns a DataFrame with MAE and MAPE per column.

        Parameters
        ----------
        actuals:
            DataFrame containing the true values for the forecast period.
            Must have the same ``time_column`` and target column names.
        """
        if self._last_forecast is None:
            raise ForesightNotFittedError()

        import numpy as np

        forecast = self._last_forecast.copy()
        forecast["ds"] = pd.to_datetime(forecast["ds"])
        actuals = actuals.copy()
        actuals[self.time_column] = pd.to_datetime(actuals[self.time_column])

        merged = pd.merge(
            actuals,
            forecast,
            left_on=self.time_column,
            right_on="ds",
            how="inner",
        )

        rows = []
        for col in self._fingerprint.forecastable_columns:
            if col not in merged.columns or f"{col}_forecast" not in merged.columns:
                continue
            y_true = merged[col].values
            y_pred = merged[f"{col}_forecast"].values
            mask = ~(pd.isna(y_true) | pd.isna(y_pred))
            if mask.sum() == 0:
                continue
            mae = float(np.mean(np.abs(y_true[mask] - y_pred[mask])))
            mape = float(
                np.mean(np.abs((y_true[mask] - y_pred[mask]) / (np.abs(y_true[mask]) + 1e-8)))
            ) * 100
            coverage = float(
                np.mean(
                    (y_true[mask] >= merged[f"{col}_lower_{int(self._uncertainty._confidence * 100)}"].values[mask])
                    & (y_true[mask] <= merged[f"{col}_upper_{int(self._uncertainty._confidence * 100)}"].values[mask])
                )
            ) if f"{col}_lower_{int(self._uncertainty._confidence * 100)}" in merged.columns else float("nan")
            rows.append({"column": col, "mae": mae, "mape_pct": mape, "interval_coverage": coverage})

        metrics = pd.DataFrame(rows)
        if self._tracker:
            self._tracker.log_accuracy(actuals, forecast, self.time_column)
        return metrics

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def fingerprint(self) -> Optional[TemporalFingerprint]:
        return self._fingerprint

    @property
    def forecastable_columns(self) -> List[str]:
        if self._fingerprint is None:
            return []
        return self._fingerprint.forecastable_columns

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_horizon(
        self, as_of: Optional[str], horizon_days: Optional[int]
    ) -> int:
        if horizon_days is not None:
            return int(horizon_days)
        if as_of is not None:
            # Use the full data end (not just training split end) as the reference
            last = self._data_end if self._data_end is not None else self._fingerprint.history_end
            target = pd.Timestamp(as_of)
            delta = (target - last).days
            return max(1, delta)
        raise ValueError("Provide either 'as_of' or 'horizon_days'.")

    def _generate_future_dates(self, horizon: int) -> pd.DatetimeIndex:
        fp = self._fingerprint
        freq_map = {"D": "D", "H": "h", "W": "W", "M": "MS"}
        return pd.date_range(
            start=fp.history_end + pd.Timedelta(days=1),
            periods=horizon,
            freq=freq_map.get(fp.freq, "D"),
        )

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "not fitted"
        return (
            f"DeltaForesight(table='{self.table}', "
            f"time_column='{self.time_column}', status={status})"
        )
