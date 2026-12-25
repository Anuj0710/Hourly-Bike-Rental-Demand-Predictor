from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

SAMPLE = {"season": 4, "mnth": 11, "hr": 17, "holiday": 0, "weekday": 2,
          "workingday": 1, "weathersit": 1, "temp": 0.4, "atemp": 0.4,
          "hum": 0.6, "windspeed": 0.2}

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_predict():
    r = client.post("/predict",json=SAMPLE)
    assert r.status_code == 200
    assert r.json()["predicted_rentals"] >= 0

def test_rejects_bad_hour():
    assert client.post("/predict", json={**SAMPLE,"hr":30}).status_code == 422

def test_rejects_missing_field():
    bad = {k: v for k,v in SAMPLE.items() if k != "temp"}
    assert client.post("/predict",json=bad).status_code == 422