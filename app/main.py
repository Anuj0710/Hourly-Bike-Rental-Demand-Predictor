""" Prediction api for hourly bike demand """

import json
import logging
import os
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from app import db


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
    event_time : datetime | None=None # hour being predicted not model output


class Actual(BaseModel):
    prediction_id : int
    actual: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status":"ok"}


@app.post("/predict")
def predict(x: Features):
    features = x.model_dump(exclude={"event_time"})
    row = pd.DataFrame([features])[FEATURES]
    value = round(max(0.0, float(model.predict(row)[0])), 1)
    try:
        prediction_id = db.log_prediction(features, value, x.event_time)
    except Exception:
        logging.exception("could not log prediction")
        prediction_id = None

    return {"predicted_rentals": value , "prediction_id": prediction_id}

@app.post("/actual")
def actual(a: Actual, x_api_key: str | None = Header(default=None)):
    key = os.getenv("API_KEY")
    if key and x_api_key != key:
        raise HTTPException(401, "invalid API KEY")
    if not db.set_actual(a.prediction_id, a.actual):
        raise HTTPException(404, "prediction not found")

    return {"status":"saved"}
