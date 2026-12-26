"""
    Prediction log. Uses postgres if DATABASE_URL is set, else local sqlite
"""

import os
from datetime import datetime, timezone

from sqlalchemy import (JSON, Column, DateTime, Float, Integer, MetaData, Table, create_engine, insert, update)

url = os.getenv("DATABASE_URL") or "sqlite:///predictions.db"
if url.startswith("postgres://"):
    url = url.replace("postgres://", "postgresql://", 1)

engine = create_engine(url, pool_pre_ping=True)
metadata = MetaData()
predictions = Table(
    "predictions", metadata,
    Column("id", Integer, primary_key=True),
    Column("created_at", DateTime(timezone=True)),
    Column("event_time", DateTime),
    Column("features", JSON),
    Column("prediction", Float),
    Column("actual", Float),
)
metadata.create_all(engine)

def log_prediction(features:dict, prediction:float, event_time) ->int:
    with engine.begin() as conn:
        result = conn.execute(insert(predictions).values(
            created_at = datetime.now(timezone.utc), event_time=event_time,
            features = features, prediction=prediction
        ))
        return result.inserted_primary_key[0]

def set_actual(prediction_id:int, actual:float)-> bool:
    with engine.begin() as conn:
        result = conn.execute(update(predictions).where(predictions.c.id == prediction_id).values(actual=actual))
        return result.rowcount == 1
