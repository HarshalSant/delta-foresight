from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class ForecastRequest(BaseModel):
    table: str = Field(..., description="Delta table path or Unity Catalog reference")
    time_column: str = Field("date", description="Datetime column name")
    target_columns: Optional[List[str]] = Field(None, description="Columns to forecast")
    as_of: Optional[str] = Field(None, description="Target future date (ISO format)")
    horizon_days: Optional[int] = Field(None, description="Days ahead to forecast", ge=1, le=365)
    confidence: float = Field(0.90, description="Prediction interval confidence level", ge=0.01, le=0.99)
    materialize_to: Optional[str] = Field(None, description="Output Delta table path")

    @field_validator("as_of", "horizon_days", mode="before")
    @classmethod
    def at_least_one_horizon(cls, v, info):
        return v

    model_config = {"json_schema_extra": {"example": {
        "table": "catalog.schema.daily_sales",
        "time_column": "sale_date",
        "target_columns": ["revenue", "order_count"],
        "as_of": "2026-09-01",
        "confidence": 0.90,
    }}}


class ForecastColumn(BaseModel):
    name: str
    forecast_values: List[float]
    lower_bound: List[float]
    upper_bound: List[float]
    interval_width: float
    confidence: float


class ForecastResponse(BaseModel):
    table: str
    generated_at: str
    horizon_days: int
    confidence: float
    freq: str
    forecastable_columns: List[str]
    dates: List[str]
    forecasts: Dict[str, ForecastColumn]
    output_path: Optional[str] = None
    mlflow_run_id: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    statsforecast_available: bool
    mlflow_available: bool
    deltalake_available: bool


class FingerprintResponse(BaseModel):
    table: str
    time_column: str
    freq: str
    history_rows: int
    history_start: str
    history_end: str
    forecastable_columns: List[str]
    column_details: Dict[str, Any]
