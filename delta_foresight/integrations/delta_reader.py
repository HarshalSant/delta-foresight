from __future__ import annotations

from typing import List, Optional

import pandas as pd

from delta_foresight.core.exceptions import DeltaReadError


class DeltaReader:
    """
    Reads Delta Lake tables in two modes:

    1. Inside Databricks  — uses the injected SparkSession.
    2. Outside Databricks — uses the `deltalake` Python library (delta-rs).
    3. Fallback           — reads Parquet files from a local path.
    """

    def __init__(self, spark=None):
        self._spark = spark

    def read(
        self,
        table_path: str,
        columns: Optional[List[str]] = None,
        timestamp_as_of: Optional[str] = None,
        version_as_of: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        try:
            if self._spark is not None:
                return self._read_spark(
                    table_path, columns, timestamp_as_of, version_as_of, limit
                )
            return self._read_deltalake(
                table_path, columns, timestamp_as_of, version_as_of, limit
            )
        except Exception as exc:
            raise DeltaReadError(table_path, str(exc)) from exc

    def read_history_snapshots(
        self,
        table_path: str,
        columns: Optional[List[str]] = None,
        n_snapshots: int = 10,
    ) -> pd.DataFrame:
        """
        Read multiple historical snapshots of a Delta table and stack them.
        Returns a DataFrame with an extra '_snapshot_version' column.
        """
        try:
            if self._spark is not None:
                return self._history_spark(table_path, columns, n_snapshots)
            return self._history_deltalake(table_path, columns, n_snapshots)
        except Exception as exc:
            raise DeltaReadError(table_path, str(exc)) from exc

    # ------------------------------------------------------------------
    # Spark path
    # ------------------------------------------------------------------

    def _read_spark(
        self,
        table_path: str,
        columns,
        timestamp_as_of,
        version_as_of,
        limit,
    ) -> pd.DataFrame:
        reader = self._spark.read.format("delta")
        if timestamp_as_of:
            reader = reader.option("timestampAsOf", timestamp_as_of)
        if version_as_of is not None:
            reader = reader.option("versionAsOf", str(version_as_of))

        # Support both path-based and catalog table references
        if table_path.startswith("/") or "://" in table_path:
            sdf = reader.load(table_path)
        else:
            sdf = self._spark.read.format("delta").table(table_path)
            if timestamp_as_of or version_as_of is not None:
                sdf = reader.load(
                    self._spark.sql(
                        f"DESCRIBE DETAIL `{table_path}`"
                    ).collect()[0]["location"]
                )

        if columns:
            sdf = sdf.select(columns)
        if limit:
            sdf = sdf.limit(limit)
        return sdf.toPandas()

    def _history_spark(self, table_path, columns, n_snapshots) -> pd.DataFrame:
        hist = (
            self._spark.sql(f"DESCRIBE HISTORY delta.`{table_path}`")
            if table_path.startswith("/")
            else self._spark.sql(f"DESCRIBE HISTORY {table_path}")
        )
        versions = [
            row["version"]
            for row in hist.select("version").limit(n_snapshots).collect()
        ]
        frames = []
        for v in versions:
            df = self._read_spark(table_path, columns, None, v, None)
            df["_snapshot_version"] = v
            frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # ------------------------------------------------------------------
    # delta-rs path
    # ------------------------------------------------------------------

    def _read_deltalake(
        self,
        table_path: str,
        columns,
        timestamp_as_of,
        version_as_of,
        limit,
    ) -> pd.DataFrame:
        from deltalake import DeltaTable

        kwargs = {}
        if timestamp_as_of:
            kwargs["as_of_datetime"] = timestamp_as_of
        if version_as_of is not None:
            kwargs["version"] = version_as_of

        dt = DeltaTable(table_path, **kwargs) if kwargs else DeltaTable(table_path)
        df = dt.to_pandas(columns=columns)
        return df.head(limit) if limit else df

    def _history_deltalake(self, table_path, columns, n_snapshots) -> pd.DataFrame:
        from deltalake import DeltaTable

        dt = DeltaTable(table_path)
        history = dt.history(limit=n_snapshots)
        versions = sorted([h["version"] for h in history], reverse=True)[:n_snapshots]

        frames = []
        for v in versions:
            try:
                df = self._read_deltalake(table_path, columns, None, v, None)
                df["_snapshot_version"] = v
                frames.append(df)
            except Exception:
                continue
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
