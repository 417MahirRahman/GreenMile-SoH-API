import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app, predictor

client = TestClient(app)
MODEL = predictor.config
MID = {**dict(zip(MODEL["features"], MODEL["scaler_mean"])), "current_abs_mean_a": 2.0}


def test_health_and_model_info():
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["cyclesRequired"] == 1
    info = client.get("/model-info").json()
    assert info["featureOrder"] == ["voltage_mean_v", "voltage_min_v", "temperature_mean_c", "temperature_max_c"]
    assert round(info["testMetrics"]["RMSE"], 4) == 0.0296
    assert info["inputCheckRange"] == {"current_abs_mean_a": [1.9, 2.1]}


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


def test_current_is_checked_but_does_not_change_the_estimate():
    normal = client.post("/predict/soh", json={"features": MID}).json()
    light_load = client.post("/predict/soh", json={"features": {**MID, "current_abs_mean_a": 0.5}}).json()
    assert light_load["predictedSoH"] == normal["predictedSoH"]
    assert normal["valid"] is True
    assert light_load["valid"] is False and light_load["outOfTrainingRange"] == ["current_abs_mean_a"]


def test_nasa_discharge_only_cycle_is_in_range():
    # Cycle 101 of B0005, averaged only over samples with current below -0.1 A, as the backend does.
    cycle = {"voltage_mean_v": 3.509, "voltage_min_v": 2.6912, "current_abs_mean_a": 2.0123, "temperature_mean_c": 32.5669, "temperature_max_c": 40.3057}
    data = client.post("/predict/soh", json={"features": cycle}).json()
    assert data["valid"] is True
    assert abs(data["predictedSoH"] - 0.7982) < 0.05


def test_clip_and_validation():
    assert predictor.predict({**MID, "voltage_mean_v": 10})["soh"] == 1.0
    assert predictor.predict({**MID, "voltage_mean_v": -10})["soh"] == 0.0
    assert client.post("/predict/soh", json={"features": {"voltage_mean_v": 3.5}}).status_code == 422
    assert client.post("/predict/soh", json={"records": []}).status_code == 422
