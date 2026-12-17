import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app, predictor

client = TestClient(app)
MODEL = predictor.config
MID = dict(zip(MODEL["features"], MODEL["scaler_mean"]))


def test_health_and_model_info():
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["cyclesRequired"] == 1
    info = client.get("/model-info").json()
    assert info["featureOrder"] == ["voltage_mean_v", "voltage_min_v", "current_abs_mean_a", "temperature_mean_c", "temperature_max_c"]
    assert round(info["testMetrics"]["RMSE"], 4) == 0.0140


def test_training_mean_gives_intercept():
    assert abs(predictor.predict(MID)["soh"] - MODEL["intercept"]) < 1e-12


def test_reference_formula_on_sample():
    sample = json.loads((Path(__file__).resolve().parent.parent / "sample_request.json").read_text())["features"]
    expected = MODEL["intercept"] + sum(c * (sample[f] - m) / s for f, c, m, s in zip(MODEL["features"], MODEL["coef"], MODEL["scaler_mean"], MODEL["scaler_scale"]))
    data = client.post("/predict/soh", json={"batteryId": "battery-001", "features": sample}).json()
    assert abs(data["predictedSoH"] - round(min(max(expected, 0), 1), 6)) < 1e-9
    assert data["valid"] is True and data["outOfTrainingRange"] == [] and data["batteryId"] == "battery-001"


def test_out_of_range_flag():
    data = client.post("/predict/soh", json={"batteryId": "B1", "features": {**MID, "voltage_mean_v": 4.0, "temperature_max_c": 30}}).json()
    assert data["valid"] is False
    assert data["outOfTrainingRange"] == ["voltage_mean_v", "temperature_max_c"]
    assert 0 <= data["predictedSoH"] <= 1


def test_clip_and_validation():
    assert predictor.predict({**MID, "voltage_mean_v": 10})["soh"] == 1.0
    assert predictor.predict({**MID, "voltage_mean_v": -10})["soh"] == 0.0
    assert client.post("/predict/soh", json={"features": {"voltage_mean_v": 3.5}}).status_code == 422
    assert client.post("/predict/soh", json={"records": []}).status_code == 422
