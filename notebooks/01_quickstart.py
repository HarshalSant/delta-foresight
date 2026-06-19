# Databricks notebook source
# MAGIC %md
# MAGIC # Delta Foresight — Quickstart
# MAGIC
# MAGIC **The first probabilistic future query layer for Delta Lake.**
# MAGIC
# MAGIC Delta Lake has `TIMESTAMP AS OF` to query your data's PAST.
# MAGIC Delta Foresight adds `FORECAST AS OF` to query your data's FUTURE.
# MAGIC
# MAGIC ```
# MAGIC -- Delta time travel (past) — already exists
# MAGIC SELECT * FROM sales TIMESTAMP AS OF '2026-01-01'
# MAGIC
# MAGIC -- Delta Foresight (future) — new!
# MAGIC forecast_as_of("catalog.schema.sales", as_of="2026-09-01")
# MAGIC ```

# COMMAND ----------
# MAGIC %pip install delta-foresight

# COMMAND ----------
# MAGIC %md ## 1. Generate sample data (or use your own Delta table)

# COMMAND ----------
import numpy as np
import pandas as pd

np.random.seed(42)
n = 180
dates = pd.date_range("2025-01-01", periods=n, freq="D")
t = np.arange(n)

daily_sales = spark.createDataFrame(pd.DataFrame({
    "sale_date":    dates,
    "revenue":      np.clip(5000 + 15*t + 800*np.sin(2*np.pi*t/7) + np.random.normal(0,200,n), 0, None),
    "order_count":  np.clip(100 + 0.3*t + 15*np.sin(2*np.pi*t/7) + np.random.normal(0,8,n), 0, None).astype(int),
    "avg_order":    np.clip(50 + 0.05*t + 5*np.sin(2*np.pi*t/30) + np.random.normal(0,3,n), 0, None),
}))

daily_sales.write.format("delta").mode("overwrite").saveAsTable("demo.delta_foresight.daily_sales")
print(f"Saved {daily_sales.count()} rows to demo.delta_foresight.daily_sales")

# COMMAND ----------
# MAGIC %md ## 2. Fit Delta Foresight and generate a forecast

# COMMAND ----------
from delta_foresight import DeltaForesight

df = DeltaForesight(
    table="demo.delta_foresight.daily_sales",
    time_column="sale_date",
    target_columns=["revenue", "order_count", "avg_order"],
    spark=spark,
)

df.fit()
print(f"Fitted on {df.fingerprint.history_rows} rows")
print(f"Detected frequency: {df.fingerprint.freq}")
print(f"Forecastable columns: {df.forecastable_columns}")

# COMMAND ----------
# MAGIC %md ## 3. Query the future — 30 days ahead with 90% confidence

# COMMAND ----------
forecast = df.predict(
    as_of="2026-07-31",
    confidence=0.90,
)
display(forecast)

# COMMAND ----------
# MAGIC %md ## 4. Materialize the forecast as a Delta table

# COMMAND ----------
df.materialize("demo.delta_foresight.daily_sales_forecast")

# COMMAND ----------
# MAGIC %md ## 5. Query the forecast with standard SQL

# COMMAND ----------
# MAGIC %sql
# MAGIC SELECT
# MAGIC   ds                          AS forecast_date,
# MAGIC   ROUND(revenue_forecast, 2)  AS revenue_forecast,
# MAGIC   ROUND(revenue_lower_90, 2)  AS revenue_90_lower,
# MAGIC   ROUND(revenue_upper_90, 2)  AS revenue_90_upper,
# MAGIC   ROUND(revenue_interval_width, 2) AS uncertainty_range
# MAGIC FROM demo.delta_foresight.daily_sales_forecast
# MAGIC ORDER BY forecast_date

# COMMAND ----------
# MAGIC %md ## 6. SQL-style `forecast_as_of` — one-liner

# COMMAND ----------
from delta_foresight.sql import forecast_as_of

result = forecast_as_of(
    table="demo.delta_foresight.daily_sales",
    as_of="2026-09-01",
    time_column="sale_date",
    confidence=0.90,
    spark=spark,
)
display(result)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 7. Register as a Spark view for SQL notebooks

# COMMAND ----------
from delta_foresight.sql import register_forecast_view

view = register_forecast_view(
    spark=spark,
    table="demo.delta_foresight.daily_sales",
    as_of="2026-09-01",
    time_column="sale_date",
)
print(f"View registered: {view}")

# COMMAND ----------
# MAGIC %sql
# MAGIC SELECT * FROM foresight_demo_delta_foresight_daily_sales LIMIT 10

# COMMAND ----------
# MAGIC %md
# MAGIC ---
# MAGIC ## What just happened?
# MAGIC
# MAGIC 1. **Temporal Fingerprint** — Delta Foresight read your table's history and extracted its statistical DNA: trend, seasonality, frequency, null rates.
# MAGIC 2. **Ensemble Forecast** — AutoARIMA + AutoETS + AutoTheta models were fitted and ensembled.
# MAGIC 3. **Conformal Prediction** — Mathematically valid prediction intervals were calibrated with guaranteed coverage.
# MAGIC 4. **Materialized to Delta** — The forecast lives as a real Delta table, queryable with SQL, shareable via Delta Sharing, governable via Unity Catalog.
# MAGIC
# MAGIC **GitHub:** https://github.com/HarshalSant/delta-foresight
# MAGIC **PyPI:** `pip install delta-foresight`
