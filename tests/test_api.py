import pytest
from fastapi.testclient import TestClient

from delta_foresight.api.app import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.1.0"
    assert "statsforecast_available" in data
    assert "mlflow_available" in data
    assert "deltalake_available" in data


def test_root():
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "Delta Foresight"


def test_forecast_missing_horizon(daily_df, monkeypatch):
    """Forecast request without as_of or horizon_days should fail gracefully."""
    resp = client.post("/forecast/", json={
        "table": "mock.schema.table",
        "time_column": "date",
    })
    assert resp.status_code in (422, 500)


def test_forecast_invalid_confidence():
    resp = client.post("/forecast/", json={
        "table": "mock.table",
        "time_column": "date",
        "horizon_days": 7,
        "confidence": 1.5,
    })
    assert resp.status_code == 422
