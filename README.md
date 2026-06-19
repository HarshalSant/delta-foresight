# Delta Foresight

[![CI](https://github.com/HarshalSant/delta-foresight/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshalSant/delta-foresight/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/delta-foresight)](https://pypi.org/project/delta-foresight/)
[![Python](https://img.shields.io/pypi/pyversions/delta-foresight)](https://pypi.org/project/delta-foresight/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Databricks](https://img.shields.io/badge/Databricks-Solution%20Accelerator-orange?logo=databricks)](https://databricks.com)
[![Tests](https://img.shields.io/badge/tests-38%20passing-brightgreen)](tests/)

> **The first probabilistic future query layer for Delta Lake.**  
> Query your data's future the same way you query its past.

```bash
pip install delta-foresight
```

---

## The Gap

Delta Lake gives you time travel **backward**:

```sql
-- ✅ Query the past  (already exists in Delta Lake)
SELECT * FROM sales TIMESTAMP AS OF '2026-01-01'
```

**Nobody gave you time travel forward — until now:**

```python
# 🆕 Query the FUTURE  (Delta Foresight)
from delta_foresight import forecast_as_of

forecast_as_of("catalog.schema.sales", as_of="2026-09-01", confidence=0.90)
```

The forecast is not a report. It is a **Delta table** — queryable with SQL, shareable via Delta Sharing, governable via Unity Catalog. The third temporal dimension of the Lakehouse.

---

## Architecture

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                       DELTA FORESIGHT  v0.1.0                               ║
║              The Third Temporal Dimension of the Lakehouse                  ║
╠═══════════════╦══════════════════╦═══════════════╦════════════════════════  ║
║               ║                  ║               ║                          ║
║  Temporal     ║  Ensemble        ║  Conformal    ║  Forecast                ║
║  Fingerprint  ║  Forecaster      ║  Uncertainty  ║  Materializer            ║
║               ║                  ║               ║                          ║
║  Reads table  ║  AutoARIMA  +    ║  Split        ║  Writes forecast as      ║
║  history via  ║  AutoETS    +    ║  Conformal    ║  Delta table:            ║
║  Delta time   ║  AutoTheta       ║  Prediction   ║  · Unity Catalog         ║
║  travel.      ║  ensemble.       ║  (guaranteed  ║  · Delta Sharing         ║
║  Extracts:    ║  Weighted        ║  coverage     ║  · Spark SQL ready       ║
║  · Frequency  ║  average +       ║  bounds).     ║  · MLflow tracked        ║
║  · Trend      ║  fallback        ║               ║                          ║
║  · Seasonality║  trend model.    ║               ║                          ║
║  · Statistics ║                  ║               ║                          ║
╠═══════════════╩══════════════════╩═══════════════╩════════════════════════  ║
║                         DATABRICKS INTEGRATIONS                              ║
║  Delta Lake · Unity Catalog · MLflow · Databricks SQL · Delta Sharing       ║
║  LakeFlow Jobs · Databricks Apps · Genie (AI/BI)                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                           SURFACE AREA                                       ║
║   Python SDK      CLI (foresight predict)      REST API (/docs)             ║
║   Databricks Notebooks                         foresight.yaml config        ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

### Data Flow

```mermaid
flowchart TD
    A[("Delta Table\n(Historical Data)")] -->|Delta Time Travel\nreads history| B

    subgraph ENGINE ["Delta Foresight Engine"]
        B["Temporal Fingerprint\nExtractor\n• Detects freq (D/H/W/M)\n• Measures trend & seasonality\n• Computes column stats"]
        B --> C["Ensemble Forecaster\nAutoARIMA + AutoETS + AutoTheta\nWeighted average"]
        C --> D["Conformal Uncertainty\nSplit conformal prediction\nGuaranteed coverage bounds"]
    end

    D --> E[("Forecast Delta Table\n• {col}_forecast\n• {col}_lower_90\n• {col}_upper_90\n• {col}_interval_width")]

    E -->|Spark SQL| F["Databricks SQL\nQuery & Dashboard"]
    E -->|Unity Catalog| G["Governance &\nLineage Tracking"]
    E -->|Delta Sharing| H["Share across\nOrganizations"]
    E -->|MLflow| I["Forecast Run\nTracking & Accuracy"]

    style A fill:#FF6B35,color:#fff
    style E fill:#FF6B35,color:#fff
    style ENGINE fill:#1B3A4B,color:#fff
```

### Internal Module Diagram

```mermaid
classDiagram
    class DeltaForesight {
        +table: str
        +time_column: str
        +target_columns: List
        +fit(df, history_days) DeltaForesight
        +predict(as_of, horizon_days, confidence) DataFrame
        +materialize(output_path) DataFrame
        +evaluate(actuals) DataFrame
        +fingerprint: TemporalFingerprint
    }

    class TemporalFingerprint {
        +time_column: str
        +freq: str
        +history_rows: int
        +forecastable_columns: List
        +columns: Dict~ColumnFingerprint~
    }

    class EnsembleForecaster {
        +fit(df, fingerprint)
        +predict(horizon) DataFrame
        +calibration_residuals(calib_df) Dict
    }

    class ConformalUncertainty {
        +calibrate(residuals, confidence)
        +apply(point_forecasts) Dict~IntervalResult~
        +interval_width(column) float
    }

    class ForecastMaterializer {
        +materialize(intervals, output_path, spark)
    }

    class DeltaReader {
        +read(table_path, timestamp_as_of)
        +read_history_snapshots(table_path)
    }

    class ForesightMLflowTracker {
        +start_run(source_table, horizon, confidence)
        +log_fingerprint(summary)
        +log_forecast_metrics(intervals)
        +log_accuracy(actuals, forecasts)
        +end_run(output_path)
    }

    DeltaForesight --> TemporalFingerprint
    DeltaForesight --> EnsembleForecaster
    DeltaForesight --> ConformalUncertainty
    DeltaForesight --> ForecastMaterializer
    DeltaForesight --> DeltaReader
    DeltaForesight --> ForesightMLflowTracker
```

---

## Quick Start

### Inside Databricks

```python
# Install
%pip install delta-foresight

from delta_foresight import DeltaForesight

# 1. Point at any Delta table
df = DeltaForesight(
    table="catalog.schema.daily_sales",
    time_column="sale_date",
    target_columns=["revenue", "order_count", "avg_order_value"],
    spark=spark,
)

# 2. Fit — analyses history, extracts temporal DNA
df.fit()

# 3. Forecast 30 days ahead with 90% prediction intervals
forecast = df.predict(as_of="2026-09-01", confidence=0.90)

# 4. Materialize as a Delta table — queryable with SQL immediately
df.materialize("catalog.delta_foresight.daily_sales_forecast")
```

```sql
-- Query the forecast with standard Databricks SQL
SELECT
    ds,
    ROUND(revenue_forecast, 2)  AS forecast,
    ROUND(revenue_lower_90, 2)  AS lower_bound,
    ROUND(revenue_upper_90, 2)  AS upper_bound
FROM catalog.delta_foresight.daily_sales_forecast
ORDER BY ds
```

### One-liner

```python
from delta_foresight.sql import forecast_as_of

result = forecast_as_of(
    table="catalog.schema.daily_sales",
    as_of="2026-09-01",
    confidence=0.90,
    spark=spark,
)
```

### Register as a Spark Temp View

```python
from delta_foresight.sql import register_forecast_view

view = register_forecast_view(spark, "catalog.schema.sales", "2026-09-01")
spark.sql(f"SELECT * FROM {view}").show()
```

### CLI

```bash
# Forecast 30 days ahead
foresight predict \
  --table catalog.schema.daily_sales \
  --as-of 2026-09-01 \
  --confidence 0.90 \
  --output /mnt/forecasts/sales

# Show table temporal DNA
foresight fingerprint --table catalog.schema.daily_sales

# Start REST API server
foresight serve --port 8080
```

### REST API

```bash
# Start server
foresight serve

# Request a forecast
curl -X POST http://localhost:8080/forecast/ \
  -H "Content-Type: application/json" \
  -d '{
    "table": "catalog.schema.daily_sales",
    "time_column": "sale_date",
    "as_of": "2026-09-01",
    "confidence": 0.90,
    "materialize_to": "/mnt/forecasts/sales"
  }'
```

OpenAPI docs at `http://localhost:8080/docs`

---

## What the Output Looks Like

```
ds          | revenue_forecast | revenue_lower_90 | revenue_upper_90 | revenue_interval_width
------------|-----------------|-----------------|-----------------|------------------------
2026-07-01  |        8,234.50 |        7,891.23 |        8,577.77 |                 686.54
2026-07-02  |        8,310.12 |        7,962.41 |        8,657.83 |                 695.42
2026-07-03  |        7,980.33 |        7,644.19 |        8,316.47 |                 672.28
...         |             ... |             ... |             ... |                    ...
```

Each row also carries: `source_table`, `generated_at`, `confidence`, `model`

---

## How It Works

### Step 1 — Temporal Fingerprint Extraction
Reads full table history via Delta time travel and extracts the table's **statistical DNA**:
- Auto-detects frequency (daily, hourly, weekly, monthly)
- Measures trend slope and strength (R²) per column
- Identifies seasonality periods via autocorrelation
- Computes null rates, ranges, and distributions

### Step 2 — Ensemble Forecasting
Fits three complementary models on the training portion of history:

| Model | Best for |
|---|---|
| **AutoARIMA** | Autocorrelation, non-stationary series |
| **AutoETS** | Exponential smoothing, multiplicative seasonality |
| **AutoTheta** | Business time series, robust to outliers |

Predictions are ensembled with configurable weights (default: equal).  
Falls back to trend extrapolation when `statsforecast` is unavailable.

### Step 3 — Conformal Prediction (Guaranteed Coverage)
Uses **split conformal prediction** — not hand-wavy confidence bands, but intervals with a mathematical coverage guarantee:

```
Calibration set residuals: r_i = |y_i - ŷ_i|

Conformal quantile (finite-sample corrected):
    q = quantile(|r|, ceil((n+1)(1-α)) / n)

Prediction interval:
    [ŷ - q,  ŷ + q]

Guarantee:  P(y_true ∈ interval) ≥ confidence
            — no distributional assumptions required
```

### Step 4 — Delta Materialization
Writes forecast as a proper Delta table:
- **Inside Databricks**: PySpark Delta writer → Unity Catalog governed
- **Outside Databricks**: `deltalake` (delta-rs) writer
- **Local dev fallback**: Parquet + metadata sidecar

---

## Use Cases

| Domain | Use Case |
|---|---|
| **Revenue & Finance** | Forecast daily/weekly revenue; predict month-end close |
| **Inventory** | Predict stock depletion before next replenishment |
| **ML Model Health** | Forecast when model AUC will breach acceptable threshold |
| **Data Quality** | Project null rate trajectory — alert before SLA breach |
| **Pipeline Capacity** | Forecast ingest volume spikes for proactive scaling |
| **Cost Management** | Predict DBU burn rate before budget overrun |
| **Feature Drift** | Forecast when upstream features will drift enough to hurt model |

---

## Databricks Integration Map

```mermaid
graph LR
    DF["Delta Foresight"] --> DL["Delta Lake\nReads history via\ntime travel"]
    DF --> UC["Unity Catalog\nForecast tables are\ngoverned assets"]
    DF --> ML["MLflow\nEvery forecast run\nis tracked"]
    DF --> SQL["Databricks SQL\nQuery forecast with\nstandard SQL"]
    DF --> DS["Delta Sharing\nShare forecasts\nacross organizations"]
    DF --> LF["LakeFlow Jobs\nSchedule daily\nforecast refresh"]
    DF --> APP["Databricks Apps\nDeploy forecast\ndashboard"]
    DF --> GN["Genie (AI/BI)\nAsk 'what will revenue\nbe next quarter?'"]

    style DF fill:#FF6B35,color:#fff
```

---

## Project Structure

```
delta-foresight/
├── delta_foresight/
│   ├── foresight.py            ← Main DeltaForesight class (primary API)
│   ├── core/
│   │   ├── config.py           ← Configuration (foresight.yaml)
│   │   └── exceptions.py       ← Typed exceptions
│   ├── engine/
│   │   ├── fingerprint.py      ← Temporal DNA extraction
│   │   ├── forecaster.py       ← Ensemble forecast (AutoARIMA/ETS/Theta)
│   │   ├── uncertainty.py      ← Conformal prediction intervals
│   │   └── materializer.py     ← Delta/Parquet writer
│   ├── integrations/
│   │   ├── delta_reader.py     ← Delta Lake reader (Spark + delta-rs)
│   │   └── mlflow_tracker.py   ← MLflow run tracking
│   ├── sql/
│   │   └── extension.py        ← forecast_as_of() + register_forecast_view()
│   ├── api/
│   │   ├── app.py              ← FastAPI application
│   │   ├── schemas.py          ← Pydantic request/response models
│   │   └── routes/             ← /forecast, /health endpoints
│   └── cli/
│       └── main.py             ← CLI: predict, fingerprint, serve
├── notebooks/
│   ├── 01_quickstart.py        ← Databricks: 5-step quickstart
│   └── 02_ml_model_health.py   ← Databricks: predict model degradation
├── tests/                      ← 38 tests, all passing
├── .github/workflows/          ← CI (test matrix) + publish to PyPI
├── foresight.yaml              ← Default configuration
└── pyproject.toml
```

---

## Configuration

```yaml
# foresight.yaml  (place in project root or ~/.foresight.yaml)
delta_foresight:
  default_freq: D              # D / H / W / M
  default_confidence: 0.90
  min_history: 30              # minimum observations to fit
  calibration_fraction: 0.20  # holdout for conformal calibration
  max_horizon_days: 365
  mlflow_experiment: /delta-foresight/forecasts
```

---

## Installation

```bash
# Core (works anywhere, no Spark needed)
pip install delta-foresight

# + Delta Lake support (read/write Delta outside Databricks)
pip install delta-foresight[delta]

# + Databricks SDK & MLflow tracking
pip install delta-foresight[databricks]

# Everything
pip install delta-foresight[all]
```

---

## Why Delta Foresight?

|  | Delta time travel | BI forecast tools | **Delta Foresight** |
|---|:---:|:---:|:---:|
| Queries the past | ✅ | ❌ | ✅ |
| Queries the future | ❌ | Partially | ✅ |
| Output is a Delta table | — | ❌ | ✅ |
| Unity Catalog governed | — | ❌ | ✅ |
| Mathematically valid intervals | — | ❌ | ✅ |
| MLflow tracked | — | ❌ | ✅ |
| Databricks-native, no extra infra | ✅ | ❌ | ✅ |
| Works without Databricks (local dev) | — | Partially | ✅ |

---

## Contributing

```bash
git clone https://github.com/HarshalSant/delta-foresight
cd delta-foresight
pip install -e ".[dev]"
pytest          # 38 tests
```

Issues and PRs welcome at [github.com/HarshalSant/delta-foresight/issues](https://github.com/HarshalSant/delta-foresight/issues)

---

## License

Apache 2.0 — see [LICENSE](LICENSE)

---

*By [Harshal Sant](https://github.com/HarshalSant) — also author of [vigil-ml](https://github.com/HarshalSant/vigil), the missing safety layer for production ML.*
