#Download the data and load the UCI hourly bike sharing data

import io
import zipfile
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
Path = Path("data/hour.csv")
FEATURES = ["season", "mnth", "hr", "holiday", "weekday", "workingday",
            "weathersit", "temp", "atemp", "hum", "windspeed"]
TARGET = "cnt"


def load() -> pd.DataFrame:
    if not Path.exists():
        Path.parent.mkdir(exist_ok=True)
        raw = urllib.request.urlopen(URL, timeout=60).read()
        zipfile.ZipFile(io.BytesIO(raw)).extract("hour.csv", Path.parent)

    return pd.read_csv(Path, parse_dates=["dteday"])

def split(df: pd.DataFrame):
    """Time-based split of 2011. 2012 is held back to simulate live traffic."""

    train = df[df.dteday < "2011-11-01"]
    valid = df[(df.dteday >= "2011-11-01") & (df.dteday < "2012-01-01")]
    return train, valid