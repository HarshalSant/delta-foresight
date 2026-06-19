from __future__ import annotations

from typing import List, Optional

import pandas as pd


def forecast_as_of(
    table: str,
    as_of: str,
    time_column: str = "date",
    target_columns: Optional[List[str]] = None,
    confidence: float = 0.90,
    spark=None,
) -> pd.DataFrame:
    """
    SQL-style entry point for Delta Foresight.

    Mirrors the semantic of Delta Lake's ``TIMESTAMP AS OF`` but projects FORWARD:

    .. code-block:: sql

        -- Delta time travel (past)
        SELECT * FROM sales TIMESTAMP AS OF '2026-01-01'

        -- Delta Foresight (future) — Python equivalent
        from delta_foresight.sql import forecast_as_of
        forecast_as_of("catalog.schema.sales", as_of="2026-09-01")

    Inside a Databricks SQL notebook you can also register it as a temp view::

        from delta_foresight.sql import register_forecast_view
        register_forecast_view(spark, "catalog.schema.sales", "2026-09-01")
        spark.sql("SELECT * FROM foresight_catalog_schema_sales").show()

    Parameters
    ----------
    table:
        Unity Catalog table reference or Delta path.
    as_of:
        ISO date string for the target future date.
    time_column:
        The datetime column in the source table.
    target_columns:
        Columns to forecast. None = all numeric columns.
    confidence:
        Prediction interval coverage (0–1).
    spark:
        SparkSession for Databricks environments.

    Returns
    -------
    pd.DataFrame with forecast + prediction intervals.
    """
    from delta_foresight.foresight import DeltaForesight

    df = DeltaForesight(
        table=table,
        time_column=time_column,
        target_columns=target_columns,
        spark=spark,
    )
    df.fit()
    return df.predict(as_of=as_of, confidence=confidence)


def register_forecast_view(
    spark,
    table: str,
    as_of: str,
    time_column: str = "date",
    target_columns: Optional[List[str]] = None,
    confidence: float = 0.90,
    view_name: Optional[str] = None,
) -> str:
    """
    Register a Delta Foresight forecast as a Spark temporary view
    so it can be queried with standard Databricks SQL.

    Returns the view name.
    """
    forecast_df = forecast_as_of(
        table=table,
        as_of=as_of,
        time_column=time_column,
        target_columns=target_columns,
        confidence=confidence,
        spark=spark,
    )
    if view_name is None:
        safe = table.replace(".", "_").replace("/", "_").replace(" ", "_")
        view_name = f"foresight_{safe}"

    sdf = spark.createDataFrame(forecast_df)
    sdf.createOrReplaceTempView(view_name)
    return view_name
