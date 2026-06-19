# Databricks notebook source
# MAGIC %md
# MAGIC # Delta Foresight — ML Model Health Forecasting
# MAGIC
# MAGIC **Use case:** Your ML models degrade over time as data drifts.
# MAGIC With Delta Foresight, you can predict when a model will breach its
# MAGIC performance threshold — before it happens.
# MAGIC
# MAGIC **Flow:**
# MAGIC 1. MLflow logs model metrics daily to a Delta table
# MAGIC 2. Delta Foresight forecasts future model performance
# MAGIC 3. Alert fires if forecast crosses the acceptable threshold

# COMMAND ----------
# MAGIC %pip install delta-foresight mlflow

# COMMAND ----------
import mlflow
import numpy as np
import pandas as pd

# Simulate 90 days of model performance history logged by MLflow
np.random.seed(7)
n = 90
dates = pd.date_range("2025-10-01", periods=n, freq="D")
t = np.arange(n)

# Gradual degradation with noise (realistic churn model trajectory)
auc        = np.clip(0.91 - 0.0008*t + np.random.normal(0, 0.005, n), 0.70, 1.0)
precision  = np.clip(0.88 - 0.0006*t + np.random.normal(0, 0.007, n), 0.60, 1.0)
recall     = np.clip(0.85 + 0.0002*t + np.random.normal(0, 0.006, n), 0.60, 1.0)

model_metrics_df = spark.createDataFrame(pd.DataFrame({
    "metric_date": dates,
    "auc":         auc,
    "precision":   precision,
    "recall":      recall,
}))
model_metrics_df.write.format("delta").mode("overwrite").saveAsTable("demo.mlops.churn_model_metrics")

# COMMAND ----------
# MAGIC %md ## Fit and forecast model health 30 days ahead

# COMMAND ----------
from delta_foresight import DeltaForesight

foresight = DeltaForesight(
    table="demo.mlops.churn_model_metrics",
    time_column="metric_date",
    target_columns=["auc", "precision", "recall"],
    spark=spark,
)

foresight.fit()

forecast = foresight.predict(horizon_days=30, confidence=0.90)

foresight.materialize("demo.mlops.churn_model_health_forecast")
display(forecast[["ds", "auc_forecast", "auc_lower_90", "auc_upper_90"]])

# COMMAND ----------
# MAGIC %md ## Alert if forecasted AUC will breach threshold

# COMMAND ----------
THRESHOLD_AUC = 0.84

breaches = forecast[forecast["auc_lower_90"] < THRESHOLD_AUC]

if not breaches.empty:
    first_breach = breaches["ds"].min()
    print(f"⚠️  AUC forecast will breach {THRESHOLD_AUC} by {first_breach.date()}")
    print(f"   Forecast AUC on that date: {breaches.loc[breaches['ds'] == first_breach, 'auc_forecast'].values[0]:.4f}")
    print(f"   Lower 90% CI: {breaches.loc[breaches['ds'] == first_breach, 'auc_lower_90'].values[0]:.4f}")
    print()
    print("Action: Schedule model retraining now to prevent production degradation.")
else:
    print(f"✅ AUC forecast stays above {THRESHOLD_AUC} for the next 30 days.")

# COMMAND ----------
# MAGIC %sql
# MAGIC -- View the complete health forecast
# MAGIC SELECT
# MAGIC   ds,
# MAGIC   ROUND(auc_forecast, 4)   AS auc_forecast,
# MAGIC   ROUND(auc_lower_90, 4)   AS auc_worst_case,
# MAGIC   ROUND(auc_upper_90, 4)   AS auc_best_case,
# MAGIC   CASE WHEN auc_lower_90 < 0.84 THEN '⚠️ BREACH RISK' ELSE '✅ OK' END AS status
# MAGIC FROM demo.mlops.churn_model_health_forecast
# MAGIC ORDER BY ds
