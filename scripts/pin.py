"""
    Write requirements-api .txt using the version that trained model
"""

from importlib.metadata import  version
from pathlib import Path

PACKAGES = ["fastapi","uvicorn","pandas","numpy","scikit-learn","joblib"]
text = "".join(f"{p}=={version(p)}\n" for p in PACKAGES)
Path("requirements-api.txt").write_text(text)
print(text)