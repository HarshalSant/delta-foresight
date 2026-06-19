from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from fastapi import APIRouter, HTTPException

from delta_foresight.api.schemas import (
    FingerprintResponse,
    ForecastColumn,
    ForecastRequest,
    ForecastResponse,
)
from delta_foresight.core.exceptions import DeltaForesightError
from delta_foresight.foresight import DeltaForesight

router = APIRouter(prefix="/forecast", tags=["forecast"])


@router.post("/", response_model=ForecastResponse)
def create_forecast(req: ForecastRequest) -> ForecastResponse:
    try:
        df = DeltaForesight(
            table=req.table,
            time_column=req.time_column,
            target_columns=req.target_columns,
        )
        df.fit()
        result = df.predict(
            as_of=req.as_of,
            horizon_days=req.horizon_days,
            confidence=req.confidence,
        )
    except DeltaForesightError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    output_path = None
    if req.materialize_to:
        try:
            df.materialize(req.materialize_to)
            output_path = req.materialize_to
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Materialize failed: {exc}")

    cols = df.forecastable_columns
    conf_pct = int(req.confidence * 100)
    forecasts: dict = {}
    for col in cols:
        if f"{col}_forecast" not in result.columns:
            continue
        forecasts[col] = ForecastColumn(
            name=col,
            forecast_values=result[f"{col}_forecast"].tolist(),
            lower_bound=result.get(f"{col}_lower_{conf_pct}", result[f"{col}_forecast"]).tolist(),
            upper_bound=result.get(f"{col}_upper_{conf_pct}", result[f"{col}_forecast"]).tolist(),
            interval_width=float(result.get(f"{col}_interval_width", pd.Series([0])).mean()),
            confidence=req.confidence,
        )

    horizon = req.horizon_days or len(result)
    return ForecastResponse(
        table=req.table,
        generated_at=datetime.now(timezone.utc).isoformat(),
        horizon_days=horizon,
        confidence=req.confidence,
        freq=df.fingerprint.freq if df.fingerprint else "D",
        forecastable_columns=cols,
        dates=[str(d) for d in result["ds"].tolist()],
        forecasts=forecasts,
        output_path=output_path,
    )


@router.post("/fingerprint", response_model=FingerprintResponse, tags=["forecast"])
def fingerprint_table(table: str, time_column: str = "date") -> FingerprintResponse:
    try:
        df = DeltaForesight(table=table, time_column=time_column)
        df.fit()
        fp = df.fingerprint
    except DeltaForesightError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return FingerprintResponse(
        table=table,
        time_column=fp.time_column,
        freq=fp.freq,
        history_rows=fp.history_rows,
        history_start=str(fp.history_start),
        history_end=str(fp.history_end),
        forecastable_columns=fp.forecastable_columns,
        column_details={
            name: {
                "mean": cf.mean,
                "std": cf.std,
                "trend_slope": cf.trend_slope,
                "trend_strength": cf.trend_strength,
                "seasonality_period": cf.seasonality_period,
                "seasonality_strength": cf.seasonality_strength,
                "null_rate": cf.null_rate,
            }
            for name, cf in fp.columns.items()
        },
    )
