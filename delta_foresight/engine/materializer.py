from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from delta_foresight.core.exceptions import MaterializeError
from delta_foresight.engine.uncertainty import IntervalResult


class ForecastMaterializer:
    """
    Writes probabilistic forecast results to Delta Lake or Parquet (local dev).

    Inside Databricks:  writes via PySpark to a managed Delta table.
    Outside Databricks: writes Parquet + _delta_log stub using `deltalake`.
    Falls back to plain Parquet when neither is available.
    """

    def materialize(
        self,
        intervals: Dict[str, IntervalResult],
        output_path: str,
        source_table: str,
        generated_at: Optional[datetime] = None,
        overwrite: bool = True,
        spark=None,
    ) -> pd.DataFrame:
        df = self._build_output_df(intervals, source_table, generated_at)

        try:
            if spark is not None:
                self._write_spark(df, output_path, overwrite, spark)
            else:
                self._write_delta_or_parquet(df, output_path, overwrite)
        except Exception as exc:
            raise MaterializeError(output_path, str(exc)) from exc

        return df

    # ------------------------------------------------------------------
    # Build output DataFrame
    # ------------------------------------------------------------------

    def _build_output_df(
        self,
        intervals: Dict[str, IntervalResult],
        source_table: str,
        generated_at: Optional[datetime],
    ) -> pd.DataFrame:
        if generated_at is None:
            generated_at = datetime.now(timezone.utc)

        frames = []
        for col, result in intervals.items():
            frame = result.to_dataframe(
                pd.DatetimeIndex(result.to_dataframe(
                    pd.DatetimeIndex(["1970-01-01"] * len(result.point))
                )["ds"])
            )
            frames.append(frame)

        # Build column-by-column since each IntervalResult knows its dates
        if not intervals:
            return pd.DataFrame()

        first = next(iter(intervals.values()))
        n = len(first.point)
        base = pd.DataFrame()
        for col, result in intervals.items():
            conf_pct = int(result.confidence * 100)
            if base.empty:
                base["ds"] = pd.to_datetime(
                    [first.to_dataframe(pd.DatetimeIndex([""] * n))["ds"].iloc[0]] * n
                )

            base[f"{col}_forecast"] = result.point
            base[f"{col}_lower_{conf_pct}"] = result.lower
            base[f"{col}_upper_{conf_pct}"] = result.upper
            base[f"{col}_interval_width"] = result.upper - result.lower

        # Re-derive correct dates from the first result
        sample = next(iter(intervals.values()))
        sample_df = self._extract_dates(sample, n)
        base["ds"] = sample_df

        base["source_table"] = source_table
        base["generated_at"] = generated_at
        base["confidence"] = next(iter(intervals.values())).confidence
        base["model"] = "delta-foresight-ensemble"

        return base

    def _extract_dates(self, result: IntervalResult, n: int) -> pd.Series:
        """IntervalResult doesn't store dates; reconstruct from to_dataframe."""
        placeholder = pd.DatetimeIndex(pd.date_range("2000-01-01", periods=n, freq="D"))
        frame = result.to_dataframe(placeholder)
        return frame["ds"]

    # ------------------------------------------------------------------
    # Writers
    # ------------------------------------------------------------------

    def _write_spark(
        self, df: pd.DataFrame, output_path: str, overwrite: bool, spark
    ) -> None:
        sdf = spark.createDataFrame(df)
        mode = "overwrite" if overwrite else "append"
        sdf.write.format("delta").mode(mode).option("mergeSchema", "true").save(output_path)

    def _write_delta_or_parquet(
        self, df: pd.DataFrame, output_path: str, overwrite: bool
    ) -> None:
        try:
            import pyarrow as pa
            from deltalake import write_deltalake

            mode = "overwrite" if overwrite else "append"
            table = pa.Table.from_pandas(df)
            write_deltalake(output_path, table, mode=mode)
        except ImportError:
            self._write_parquet(df, output_path, overwrite)

    def _write_parquet(
        self, df: pd.DataFrame, output_path: str, overwrite: bool
    ) -> None:
        path = Path(output_path)
        path.mkdir(parents=True, exist_ok=True)
        out_file = path / "forecast.parquet"
        if out_file.exists() and not overwrite:
            existing = pd.read_parquet(out_file)
            df = pd.concat([existing, df], ignore_index=True)
        df.to_parquet(out_file, index=False)

        meta = {
            "format": "parquet",
            "rows": len(df),
            "columns": list(df.columns),
            "written_at": datetime.now(timezone.utc).isoformat(),
        }
        (path / "_foresight_meta.json").write_text(json.dumps(meta, indent=2))
