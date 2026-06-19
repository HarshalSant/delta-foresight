from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd


class ForesightMLflowTracker:
    """
    Logs forecast runs and accuracy metrics to MLflow.
    Silently no-ops when MLflow is not installed so the library
    works in non-Databricks environments without any extra setup.
    """

    def __init__(self, experiment_name: str = "/delta-foresight/forecasts"):
        self._experiment_name = experiment_name
        self._run_id: Optional[str] = None
        self._available = self._check_mlflow()

    def _check_mlflow(self) -> bool:
        try:
            import mlflow  # noqa: F401
            return True
        except ImportError:
            return False

    def start_run(self, source_table: str, horizon_days: int, confidence: float) -> Optional[str]:
        if not self._available:
            return None
        import mlflow

        mlflow.set_experiment(self._experiment_name)
        run = mlflow.start_run(run_name=f"forecast_{source_table.replace('/', '_')}")
        self._run_id = run.info.run_id

        mlflow.set_tags({
            "source_table": source_table,
            "tool": "delta-foresight",
            "version": "0.1.0",
        })
        mlflow.log_params({
            "horizon_days": horizon_days,
            "confidence": confidence,
            "generated_at": datetime.utcnow().isoformat(),
        })
        return self._run_id

    def log_fingerprint(self, fingerprint_summary: Dict[str, Any]) -> None:
        if not self._available or self._run_id is None:
            return
        import mlflow
        mlflow.log_params({f"fp_{k}": str(v) for k, v in fingerprint_summary.items()})

    def log_forecast_metrics(self, intervals: Dict[str, Any]) -> None:
        if not self._available or self._run_id is None:
            return
        import mlflow
        for col, result in intervals.items():
            mlflow.log_metrics({
                f"{col}_interval_width": float(result.quantile_used * 2),
                f"{col}_confidence": result.confidence,
            })

    def log_accuracy(self, actuals: pd.DataFrame, forecasts: pd.DataFrame, time_col: str) -> None:
        """Compare forecasts vs actuals and log MAPE, MAE per column."""
        if not self._available or self._run_id is None:
            return
        import mlflow
        import numpy as np

        shared_dates = pd.to_datetime(actuals[time_col]).isin(
            pd.to_datetime(forecasts.get("ds", pd.Series(dtype="datetime64[ns]")))
        )
        actuals_aligned = actuals.loc[shared_dates]

        metrics = {}
        for col in actuals_aligned.columns:
            if col == time_col or f"{col}_forecast" not in forecasts.columns:
                continue
            y_true = actuals_aligned[col].values
            y_pred = forecasts.set_index("ds").reindex(
                actuals_aligned[time_col].values
            )[f"{col}_forecast"].values

            mask = ~(pd.isna(y_true) | pd.isna(y_pred))
            if mask.sum() == 0:
                continue
            mae = float(np.mean(np.abs(y_true[mask] - y_pred[mask])))
            mape = float(
                np.mean(np.abs((y_true[mask] - y_pred[mask]) / (np.abs(y_true[mask]) + 1e-8)))
            ) * 100
            metrics[f"{col}_mae"] = mae
            metrics[f"{col}_mape"] = mape

        if metrics:
            mlflow.log_metrics(metrics)

    def end_run(self, output_path: Optional[str] = None) -> None:
        if not self._available or self._run_id is None:
            return
        import mlflow
        if output_path:
            mlflow.log_param("output_path", output_path)
        mlflow.end_run()
        self._run_id = None
