import math

from pydantic import BaseModel, Field, field_validator


class CycleFeatures(BaseModel):
    """Five measurements of ONE completed discharge cycle (report Table 3.2).

    Four are model inputs. The mean current is only checked against the training load.
    """

    voltage_mean_v: float = Field(..., description="Mean discharge-cycle voltage in volts.")
    voltage_min_v: float = Field(..., description="Minimum discharge-cycle voltage in volts.")
    current_abs_mean_a: float = Field(..., description="Mean absolute discharge current in amperes.")
    temperature_mean_c: float = Field(..., description="Mean discharge-cycle battery temperature in °C.")
    temperature_max_c: float = Field(..., description="Maximum discharge-cycle battery temperature in °C.")

    @field_validator("*")
    @classmethod
    def finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value


class SoHPredictionRequest(BaseModel):
    batteryId: str | None = Field(default=None, max_length=200, description="Optional GreenMile battery identifier.")
    features: CycleFeatures = Field(..., description="Features of the latest completed discharge cycle.")


class SoHPredictionResponse(BaseModel):
    batteryId: str | None
    predictedSoH: float
    predictedSoHPercent: float
    outOfTrainingRange: list[str]
    valid: bool
    cyclesRequired: int
    model: str
    modelVersion: str
    note: str
