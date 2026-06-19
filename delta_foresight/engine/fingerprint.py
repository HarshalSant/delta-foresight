from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from delta_foresight.core.exceptions import InsufficientHistoryError, NoForecastableColumnsError


@dataclass
class ColumnFingerprint:
    name: str
    dtype: str
    mean: float
    std: float
    min_val: float
    max_val: float
    null_rate: float
    trend_slope: float        # linear trend per observation
    trend_strength: float     # R² of linear fit (0–1)
    seasonality_period: int   # dominant seasonal period in observations
    seasonality_strength: float  # 0–1 strength of seasonal signal
    is_forecastable: bool


@dataclass
class TemporalFingerprint:
    time_column: str
    freq: str                 # detected frequency string ('D', 'H', 'W', 'M')
    freq_seconds: float       # median interval in seconds
    history_rows: int
    history_start: pd.Timestamp
    history_end: pd.Timestamp
    columns: Dict[str, ColumnFingerprint] = field(default_factory=dict)

    @property
    def forecastable_columns(self) -> List[str]:
        return [name for name, cf in self.columns.items() if cf.is_forecastable]


def _detect_freq(timestamps: pd.Series) -> Tuple[str, float]:
    deltas = timestamps.sort_values().diff().dropna()
    median_sec = deltas.dt.total_seconds().median()
    if median_sec <= 0:
        return "D", 86400.0
    if median_sec < 3600 * 2:
        return "H", 3600.0
    if median_sec < 86400 * 2:
        return "D", 86400.0
    if median_sec < 86400 * 8:
        return "W", 86400.0 * 7
    return "M", 86400.0 * 30


def _detect_seasonality(values: np.ndarray, max_period: int = 52) -> Tuple[int, float]:
    """Return (dominant_period, strength) using autocorrelation."""
    n = len(values)
    if n < max_period * 2:
        return 1, 0.0

    v = values - values.mean()
    acf = np.correlate(v, v, mode="full")[n - 1:]
    acf = acf[1:max_period + 1] / (acf[0] + 1e-10)

    if len(acf) == 0:
        return 1, 0.0

    best_lag = int(np.argmax(acf)) + 1
    strength = float(np.clip(acf[best_lag - 1], 0, 1))
    return best_lag, strength


def _detect_trend(values: np.ndarray) -> Tuple[float, float]:
    """Return (slope_per_obs, r_squared)."""
    n = len(values)
    if n < 3:
        return 0.0, 0.0
    x = np.arange(n, dtype=float)
    slope, intercept, r, _, _ = stats.linregress(x, values)
    return float(slope), float(r ** 2)


def extract_fingerprint(
    df: pd.DataFrame,
    time_column: str,
    target_columns: Optional[List[str]] = None,
    min_history: int = 30,
) -> TemporalFingerprint:
    """Analyse a DataFrame and extract its temporal DNA."""
    if time_column not in df.columns:
        raise ValueError(f"Time column '{time_column}' not found in DataFrame.")

    df = df.copy()
    df[time_column] = pd.to_datetime(df[time_column])
    df = df.sort_values(time_column).reset_index(drop=True)

    if len(df) < min_history:
        raise InsufficientHistoryError(found=len(df), required=min_history)

    freq, freq_sec = _detect_freq(df[time_column])

    # Choose numeric columns for forecasting
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_columns:
        numeric_cols = [c for c in target_columns if c in df.columns and c != time_column]
    else:
        numeric_cols = [c for c in numeric_cols if c != time_column]

    if not numeric_cols:
        raise NoForecastableColumnsError(table="<dataframe>")

    col_fingerprints: Dict[str, ColumnFingerprint] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < min_history:
            is_forecastable = False
            col_fingerprints[col] = ColumnFingerprint(
                name=col, dtype=str(df[col].dtype),
                mean=float(series.mean()) if len(series) else 0.0,
                std=float(series.std()) if len(series) else 0.0,
                min_val=float(series.min()) if len(series) else 0.0,
                max_val=float(series.max()) if len(series) else 0.0,
                null_rate=float(df[col].isna().mean()),
                trend_slope=0.0, trend_strength=0.0,
                seasonality_period=1, seasonality_strength=0.0,
                is_forecastable=False,
            )
            continue

        values = series.values.astype(float)
        slope, r2 = _detect_trend(values)
        season_period, season_strength = _detect_seasonality(values)

        col_fingerprints[col] = ColumnFingerprint(
            name=col,
            dtype=str(df[col].dtype),
            mean=float(np.mean(values)),
            std=float(np.std(values)),
            min_val=float(np.min(values)),
            max_val=float(np.max(values)),
            null_rate=float(df[col].isna().mean()),
            trend_slope=slope,
            trend_strength=r2,
            seasonality_period=season_period,
            seasonality_strength=season_strength,
            is_forecastable=True,
        )

    return TemporalFingerprint(
        time_column=time_column,
        freq=freq,
        freq_seconds=freq_sec,
        history_rows=len(df),
        history_start=df[time_column].iloc[0],
        history_end=df[time_column].iloc[-1],
        columns=col_fingerprints,
    )
