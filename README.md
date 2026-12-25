# GreenMile SoH AI Service

FastAPI inference service for the GreenMile **Ridge regression** battery
State-of-Health model (report Sections 3.9 to 3.12). It replaces the earlier
LSTM service (10 cycles, 7 features).

- **Input:** five measurements of **one** completed discharge cycle (the latest
  one), averaged over discharging samples only (current below -0.1 A), the same
  rule the backend uses. Four are model features: mean and minimum voltage, mean
  and maximum temperature. Mean current is only checked: it must be 1.9 to 2.1 A,
  because the model was trained at a constant 2 A. Duration is not used, because
  at a constant current it equals SoH by definition. Cycle number is not used,
  because it is a timeline of one cell.
- **Model:** standardise each feature with the training mean and standard
  deviation (Eq. 3.6), weighted sum plus intercept, clip to [0, 1] (Eq. 3.8).
  Trained on NASA B0005/B0006/B0007, tested on unseen B0018:
  RMSE 0.0296, MAE 0.0271, R² 0.843. With each of the four cells held out in turn,
  the mean RMSE is 0.045. Version 2.0 reported 0.0140, but its
  features also averaged the rest period after each discharge.
- **Range check:** any feature outside the range seen in training, or a current
  outside 1.9 to 2.1 A, is returned
  in `outOfTrainingRange` and `valid` is `false`. The backend stores such
  estimates with the flag and does not use them as a valid SoH.

The whole model is `model/greenmile_ridge_soh.json` (exported by
`evaluation/greenmile_evaluation.py export`). No PyTorch, NumPy or scikit-learn is needed at
run time, so the service starts fast and fits a free Render instance.

## How the model was chosen

`evaluation/` holds the code, the notebook and the results of all 1,029 runs behind
the model comparison in the report. Start with
[`GreenMile_SoH_Evaluation.ipynb`](evaluation/GreenMile_SoH_Evaluation.ipynb).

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
    "current_abs_mean_a": 2.0,
    "temperature_mean_c": 32.5,
    "temperature_max_c": 39.8
  }
}
```

Response:

```json
{
  "batteryId": "battery-001",
  "predictedSoH": 0.838629,
  "predictedSoHPercent": 83.86,
  "outOfTrainingRange": [],
  "valid": true,
  "cyclesRequired": 1,
  "model": "GreenMileRidgeSoH",
  "modelVersion": "3.0",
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
