from fastapi import FastAPI

from app.model import GreenMilePredictor
from app.schemas import SoHPredictionRequest, SoHPredictionResponse

predictor = GreenMilePredictor()

app = FastAPI(
    title="GreenMile SoH AI Service",
    version=predictor.config["version"],
    description="FastAPI inference service for the GreenMile Ridge regression State-of-Health model.",
)


@app.get("/")
def root():
    return {"service": "GreenMile SoH AI Service", "status": "running", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": predictor.config["model_name"],
        "modelVersion": predictor.config["version"],
        "cyclesRequired": predictor.cycles_required,
        "inputFeatures": predictor.feature_order,
    }


@app.get("/model-info")
def model_info():
    c = predictor.config
    return {
        "model": c["model_name"],
        "modelVersion": c["version"],
        "algorithm": "Ridge regression",
        "alpha": c["alpha"],
        "cyclesRequired": predictor.cycles_required,
        "featureOrder": predictor.feature_order,
        "trainingBatteries": c["training_batteries"],
        "validation": c["validation"],
        "unseenTestBattery": c["unseen_test_battery"],
        "testMetrics": c["test_metrics"],
        "trainingFeatureRange": c["training_feature_range"],
        "inputCheckRange": c.get("input_check_range", {}),
        "caution": c["caution"],
    }


@app.post("/predict/soh", response_model=SoHPredictionResponse)
def predict_soh(request: SoHPredictionRequest):
    result = predictor.predict(request.features.model_dump())
    soh = result["soh"]
    out = result["out_of_training_range"]
    return SoHPredictionResponse(
        batteryId=request.batteryId,
        predictedSoH=round(soh, 6),
        predictedSoHPercent=round(soh * 100.0, 2),
        outOfTrainingRange=out,
        valid=not out,
        cyclesRequired=predictor.cycles_required,
        model=predictor.config["model_name"],
        modelVersion=predictor.config["version"],
        note=(
            "AI-estimated SoH from a Ridge model trained on NASA 18650 cells at 2 A discharge. "
            + ("Some inputs are outside the training range, so this estimate should not be shown as a valid SoH." if out
               else "Not ground truth for a different real-world battery without validation.")
        ),
    )
