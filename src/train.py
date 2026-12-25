"""
    Train the baseline model and track them in mlflow, save the best
"""

import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from data import FEATURES, TARGET, load, split

def score(y, pred):
    return {"mae": mean_absolute_error(y,pred),
            "rmse":root_mean_squared_error(y,pred)}

def main():
    train, valid = split(load())
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("bike_demand")

    # Baseline: average demand for this hour on working / non-working days
    keys=["hr","workingday"]
    table = train.groupby(keys)[TARGET].mean().rename("pred").reset_index()
    pred = valid[keys].merge(table, on=keys, how="left")["pred"]
    pred = pred.fillna(train[TARGET].mean())
    with mlflow.start_run(run_name="baseline"):
        baseline = score(valid[TARGET], pred)
        mlflow.log_metrics(baseline)

    print("baseline",baseline)

    best = None
    for lr, leaves in [(0.1,31),(0.05,31),(0.05,63)]:
        params = {"learning_rate": lr, "max_leaf_nodes": leaves,
                          "max_iter": 300, "loss": "poisson", "random_state": 42}

        with mlflow.start_run(run_name=f"hgb-lr{lr}-leaves{leaves}"):
            model = HistGradientBoostingRegressor(**params)
            model.fit(train[FEATURES],train[TARGET])
            metrics = score(valid[TARGET], np.clip(model.predict(valid[FEATURES]),0,None))
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
        print(params["learning_rate"],leaves,metrics)
        if best is None or metrics["mae"] < best[1]["mae"]:
            best = (model, metrics, params)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(best[0], "models/models.joblib")
    info = {"features": FEATURES, "params": best[2],
            "valid": best[1], "baseline":baseline}
    Path("models/metadata.json").write_text(json.dumps(info, indent=2))
    print("Saved best model:", best[1])


if __name__ == "__main__":
    main()
