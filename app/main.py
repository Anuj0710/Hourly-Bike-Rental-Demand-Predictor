""" Prediction api for hourly bike demand """

import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

ROOT = Path(__file__).resolve().parent.parent
model = joblib.load(ROOT / "models" / "models.joblib")
FEATURES = json.loads((ROOT / "models" / "metadata.json").read_text())["features"]

app = FastAPI(title="Bike demand api")

class Features(BaseModel):
    """Same scaling as the UCI data: temp/41, atemp/50, hum/100, windspeed/67."""
    model_config = ConfigDict(extra="forbid")

    season: int = Field(ge=1, le=4)
    mnth: int = Field(ge=1, le=12)
    hr: int = Field(ge=0, le=23)
    holiday: int = Field(ge=0, le=1)
    weekday: int = Field(ge=0, le=6)
    workingday: int = Field(ge=0, le=1)
    weathersit: int = Field(ge=1, le=4)
    temp: float = Field(ge=0, le=1)
    atemp: float = Field(ge=0, le=1)
    hum: float = Field(ge=0, le=1)
    windspeed: float = Field(ge=0, le=1)

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/predict")
def predict(x: Features):
    row = pd.DataFrame([x.model_dump()])[FEATURES]
    return {"predicted_rentals": round(max(0.0,float(model.predict(row)[0])),1)}

