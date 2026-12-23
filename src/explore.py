"""
    Quick look at the data. Save plot to report
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import TARGET, load

df = load()
print(df.shape)
print(df.isna().sum().sum(), "missing values")
print(df[TARGET].describe())
print(df.groupby(df.dteday.dt.year)[TARGET].mean())

Path("reports").mkdir(exist_ok=True)

for col in ['hr','mnth','weathersit']:
    df.groupby(col)[TARGET].mean().plot(kind="bar",title=f"Mean rentals by {col}")
    plt.tight_layout()
    plt.savefig(f"Reports/{col}.png")
    plt.close()