# GreenMile SoH AI Service

FastAPI inference service for the GreenMile **Ridge regression** battery
State-of-Health model (report Sections 3.9 to 3.12). It replaces the earlier
LSTM service (10 cycles, 7 features).

- **Input:** the five physical features of **one** completed discharge cycle
  (the latest one). Cycle number and discharge duration are not used: the
  leave-one-battery-out study showed they act as cell-specific timelines and
  hurt accuracy on an unseen cell.
- **Model:** standardise each feature with the training mean and standard
  deviation (Eq. 3.6), weighted sum plus intercept, clip to [0, 1] (Eq. 3.8).
  Trained on NASA B0005/B0006/B0007, tested once on unseen B0018:
  RMSE 0.0140, MAE 0.0119, R² 0.964.
- **Range check:** any feature outside the range seen in training is returned
  in `outOfTrainingRange` and `valid` is `false`. The backend stores such
  estimates with the flag and does not use them as a valid SoH.

The whole model is `model/greenmile_ridge_soh.json` (exported by
`greenmile_export_ridge.py`). No PyTorch, NumPy or scikit-learn is needed at
run time, so the service starts fast and fits a free Render instance.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open http://127.0.0.1:8000/docs, `/health` or `/model-info`.

## Prediction endpoint

`POST /predict/soh` (example body in `sample_request.json`):

```json
{
  "batteryId": "battery-001",
  "features": {
    "voltage_mean_v": 3.5,
    "voltage_min_v": 2.38,
    "current_abs_mean_a": 1.85,
    "temperature_mean_c": 32.5,
    "temperature_max_c": 39.8
  }
}
```

Response:

```json
{
  "batteryId": "battery-001",
  "predictedSoH": 0.832019,
  "predictedSoHPercent": 83.2,
  "outOfTrainingRange": [],
  "valid": true,
  "cyclesRequired": 1,
  "model": "GreenMileRidgeSoH",
  "modelVersion": "2.0",
  "note": "..."
}
```

## Tests

```powershell
pip install -r requirements-dev.txt
pytest -q
```

## Deploy (Render)

Build command `pip install -r requirements.txt`, start command
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`, health check `/health`.
Then set `AI_SERVICE_URL` on the Node backend to the Render URL.

The NASA-trained estimate is not ground truth for a different real-world
battery without validation; show it as "AI estimated SoH".
