from test_api import SAMPLE, client


def test_log_then_add_actual():
    pid = client.post("/predict",json=SAMPLE).json()["prediction_id"]
    assert pid is not None
    r = client.post("/actual",json={"prediction_id":pid, "actual":120})
    assert r.status_code == 200

def test_unknown_prediction():
    r = client.post("/actual",json={"prediction_id":999999, "actual":1})
    assert r.status_code == 404