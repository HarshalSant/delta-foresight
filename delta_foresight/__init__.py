"""
Delta Foresight — The first probabilistic future query layer for Delta Lake.

Query your data's future the same way you query its past.

    from delta_foresight import DeltaForesight

    df = DeltaForesight("catalog.schema.daily_sales", time_column="sale_date")
    df.fit()
    forecast = df.predict(as_of="2026-09-01", confidence=0.90)
    df.materialize("delta_foresight.daily_sales_forecast")

"""

from delta_foresight.foresight import DeltaForesight
from delta_foresight.sql.extension import forecast_as_of, register_forecast_view

__version__ = "0.1.0"
__author__ = "Harshal Sant"
__all__ = ["DeltaForesight", "forecast_as_of", "register_forecast_view", "__version__"]
