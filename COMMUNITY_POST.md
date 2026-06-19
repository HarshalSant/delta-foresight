# DATABRICKS COMMUNITY POST
# Post this at: https://community.databricks.com → Knowledge Sharing Hub → New Article
# Title: Delta Foresight — Querying Your Delta Table's Future (The Third Temporal Dimension)

---

**Title:** Delta Foresight — The Third Temporal Dimension of Delta Lake

**Tags:** delta-lake, forecasting, mlops, time-series, unity-catalog, open-source, solution-accelerator

---

## Post Body

---

### The Gap Nobody Has Closed

Delta Lake gives you time travel **backward**:

```sql
SELECT * FROM sales TIMESTAMP AS OF '2026-01-01'
```

But what about forward? What will your Delta table look like **next month**?

Every current tool gives you one of two answers:
- A static report (Excel, BI dashboard — not a Delta table)
- A standalone forecasting model (disconnected from the Lakehouse)

Nobody has built **probabilistic future queries as a first-class Delta concept** — until now.

---

### Introducing Delta Foresight

**GitHub:** https://github.com/HarshalSant/delta-foresight
**PyPI:** `pip install delta-foresight`

```python
from delta_foresight import DeltaForesight

df = DeltaForesight(
    table="catalog.schema.daily_sales",
    time_column="sale_date",
    spark=spark,
)

df.fit()
forecast = df.predict(as_of="2026-09-01", confidence=0.90)
df.materialize("catalog.delta_foresight.daily_sales_forecast")
```

The output is a **real Delta table** — queryable with SQL, shareable via Delta Sharing, governable via Unity Catalog:

```sql
SELECT ds, revenue_forecast, revenue_lower_90, revenue_upper_90
FROM catalog.delta_foresight.daily_sales_forecast
ORDER BY ds
```

---

### What Makes It Different

**1. The forecast IS a Delta table**
Not a report. Not an export. The forecast materializes as a proper Delta table with the same governance, sharing, and queryability as your production data.

**2. Mathematically valid prediction intervals**
Uses **conformal prediction** — not hand-wavy "80% confidence" but a technique with proven coverage guarantees regardless of the underlying distribution. If you ask for 90%, the true value falls in the interval ≥90% of the time.

**3. Learns your specific table's temporal DNA**
Detects frequency, trend, seasonality, and cross-column correlations from your table's own history via Delta time travel. No manual configuration.

**4. MLflow tracking built in**
Every forecast run is logged to MLflow — horizon, confidence, accuracy vs. actuals — giving you a full audit trail of your forecasting decisions.

**5. Works inside and outside Databricks**
- Inside Databricks: uses PySpark + managed Unity Catalog Delta tables
- Outside Databricks: uses `deltalake` (delta-rs)
- Local dev: Parquet fallback — no Databricks needed to get started

---

### Real Use Cases

| Use Case | Query |
|---|---|
| Revenue planning | `predict(as_of="2026-Q3-end")` |
| ML model health | Forecast AUC — alert before breach |
| Inventory | Predict stock depletion date |
| Cost management | Forecast DBU burn rate |
| Data quality | Forecast null rate trajectory |
| Pipeline capacity | Forecast ingest volume spikes |

---

### Architecture

```
Your Delta Table (history)
    │
    ├── TIMESTAMP AS OF (past)     ← Delta Lake (exists)
    │
    └── FORECAST AS OF (future)    ← Delta Foresight (new)
            │
            ├── Temporal Fingerprint  (trend, seasonality, freq)
            ├── Ensemble Forecast     (AutoARIMA + AutoETS + AutoTheta)
            ├── Conformal Uncertainty (guaranteed coverage)
            └── Delta Materializer   (writes back as Delta table)
```

---

### Install

```bash
pip install delta-foresight
pip install delta-foresight[databricks]   # + MLflow + Databricks SDK
pip install delta-foresight[delta]        # + deltalake (outside Databricks)
```

---

### Notebooks

- [01 Quickstart](notebooks/01_quickstart.py) — Forecast daily sales in 5 steps
- [02 ML Model Health](notebooks/02_ml_model_health.py) — Predict when your model will degrade

---

### CLI

```bash
foresight predict --table catalog.schema.daily_sales --as-of 2026-09-01
foresight fingerprint --table catalog.schema.daily_sales
foresight serve  # REST API at :8080/docs
```

---

### Feedback Welcome

This is v0.1.0 — I'd love feedback from the community:
- Which use cases matter most to your team?
- What Databricks integrations should be prioritized next?
- Would you like a Databricks Marketplace listing?

GitHub Issues: https://github.com/HarshalSant/delta-foresight/issues

---

*Also the author of [vigil-ml](https://github.com/HarshalSant/vigil) — the missing safety layer for production ML.*
