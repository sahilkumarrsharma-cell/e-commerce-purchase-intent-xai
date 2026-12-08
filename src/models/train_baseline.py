"""Week-1 thin slice: raw CSV -> preprocessing -> baseline model -> saved artifact."""

from __future__ import annotations

import json

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.config.settings import Settings, load_settings
from src.data.loader import load_data
from src.features.engineering import SessionFeatureEngineer
from src.preprocessing.pipeline import build_preprocessor
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def split(df, cfg: Settings):
    """Stratified, seeded train/test split (identical on every run)."""
    X, y = df[cfg.columns.all_features], df[cfg.target]
    return train_test_split(X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed)


def build_model(cfg: Settings) -> Pipeline:
    return Pipeline(
        [
            ("features", SessionFeatureEngineer()),
            ("prep", build_preprocessor(cfg)),
            (
                "clf",
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=cfg.seed),
            ),
        ]
    )


def evaluate(model: Pipeline, X, y, threshold: float) -> dict[str, float]:
    """Imbalance-aware metrics; PR-AUC and recall lead, accuracy is for completeness."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y, proba),
        "recall": recall_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "accuracy": accuracy_score(y, pred),
    }


def main() -> None:
    cfg = load_settings()
    df = load_data(cfg)
    X_tr, X_te, y_tr, y_te = split(df, cfg)

    model = build_model(cfg)
    cv = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    cv_pr = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="average_precision")
    log.info("CV PR-AUC: %.3f +/- %.3f", cv_pr.mean(), cv_pr.std())

    model.fit(X_tr, y_tr)
    metrics = {k: round(float(v), 4) for k, v in evaluate(model, X_te, y_te, cfg.threshold).items()}
    metrics["cv_pr_auc_mean"] = round(float(cv_pr.mean()), 4)
    log.info("Test metrics: %s", metrics)

    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cfg.model_dir / "baseline_logreg.joblib")
    (cfg.model_dir / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Saved model + metrics to %s", cfg.model_dir)


if __name__ == "__main__":
    main()
