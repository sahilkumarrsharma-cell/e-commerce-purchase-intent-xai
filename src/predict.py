"""One-line prediction using the saved pipeline (same preprocessing as training)."""

from __future__ import annotations

import joblib
import pandas as pd

from src.config.settings import load_settings
from src.data.loader import load_data


def predict(model_name: str = "best_model.joblib", n: int = 5) -> pd.DataFrame:
    cfg = load_settings()
    model = joblib.load(cfg.model_dir / model_name)
    df = load_data(cfg).sample(n, random_state=cfg.seed)
    proba = model.predict_proba(df[cfg.columns.all_features])[:, 1]
    return pd.DataFrame({"actual": df[cfg.target].values, "purchase_probability": proba.round(3)})


if __name__ == "__main__":
    print(predict())
