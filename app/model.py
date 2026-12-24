"""GreenMile Ridge SoH model (report Section 3.9, Eq. 3.6 and 3.8).

The model is fully defined by model/greenmile_ridge_soh.json, exported by
greenmile_export_ridge.py. Inference is four multiplications, so no
scikit-learn, NumPy or PyTorch is needed at run time. predict() matches the
reference predict_soh() in the export script.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("GREENMILE_MODEL_PATH", ROOT_DIR / "model" / "greenmile_ridge_soh.json"))


class GreenMilePredictor:
    def __init__(self, path: Path = MODEL_PATH) -> None:
        with open(path, "r", encoding="utf-8") as f:
            self.config: dict[str, Any] = json.load(f)
        self.feature_order: list[str] = self.config["features"]
        n = len(self.feature_order)
        for key in ("scaler_mean", "scaler_scale", "coef"):
            if len(self.config[key]) != n:
                raise RuntimeError(f"{key} length does not match the feature count.")
        if any(s <= 0 for s in self.config["scaler_scale"]):
            raise RuntimeError("Scaler scale values must be positive.")
        self.cycles_required = int(self.config.get("cycles_required", 1))

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        """Standardise (Eq. 3.6), weighted sum plus intercept, clip to [0, 1] (Eq. 3.8)."""
        c = self.config
        total = float(c["intercept"])
        for j, name in enumerate(self.feature_order):
            z = (float(features[name]) - c["scaler_mean"][j]) / c["scaler_scale"][j]
            total += c["coef"][j] * z
        soh = min(max(total, 0.0), 1.0)
        out_of_range = [
            name for name in self.feature_order
            if not (c["training_feature_range"][name][0] <= float(features[name]) <= c["training_feature_range"][name][1])
        ]
        # Checked but not used in the sum: the model is only valid near the 2 A training load.
        out_of_range += [
            name for name, (low, high) in c.get("input_check_range", {}).items()
            if not low <= float(features[name]) <= high
        ]
        return {"soh": soh, "out_of_training_range": out_of_range}
