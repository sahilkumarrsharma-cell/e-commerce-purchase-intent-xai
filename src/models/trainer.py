"""Reusable six-model training, evaluation, thresholding, and persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config.settings import Settings
from src.features.engineering import SessionFeatureEngineer
from src.preprocessing.pipeline import build_preprocessor
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ModelResult:
    name: str
    model: Pipeline
    cv_metrics: dict[str, float]
    test_metrics: dict[str, float]
    threshold: float


class ModelTrainer:
    """Train and compare supported classifiers through one interface."""

    MODEL_NAMES = (
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
    )

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.results: list[ModelResult] = []

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        X = df[self.cfg.columns.all_features]
        y = df[self.cfg.target]
        return train_test_split(
            X,
            y,
            test_size=self.cfg.test_size,
            stratify=y,
            random_state=self.cfg.seed,
        )

    def build_model(self, name: str) -> Pipeline:
        if name not in self.MODEL_NAMES:
            raise ValueError(f"Unknown model '{name}'. Choose from {self.MODEL_NAMES}")

        classifiers: dict[str, ClassifierMixin] = {
            "logistic_regression": LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=self.cfg.seed
            ),
            "decision_tree": DecisionTreeClassifier(
                class_weight="balanced", random_state=self.cfg.seed
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=self.cfg.seed,
                n_jobs=-1,
            ),
        }
        if name == "xgboost":
            try:
                from xgboost import XGBClassifier
            except ImportError as exc:
                raise RuntimeError("XGBoost is not installed") from exc
            classifiers[name] = XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=self.cfg.seed,
                n_jobs=-1,
                eval_metric="logloss",
            )
        elif name == "lightgbm":
            try:
                from lightgbm import LGBMClassifier
            except ImportError as exc:
                raise RuntimeError("LightGBM is not installed") from exc
            classifiers[name] = LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                class_weight="balanced",
                random_state=self.cfg.seed,
                n_jobs=-1,
                verbosity=-1,
            )
        elif name == "catboost":
            try:
                from catboost import CatBoostClassifier
            except ImportError as exc:
                raise RuntimeError("CatBoost is not installed") from exc
            classifiers[name] = CatBoostClassifier(
                iterations=300,
                learning_rate=0.05,
                depth=6,
                auto_class_weights="Balanced",
                random_seed=self.cfg.seed,
                verbose=False,
            )

        return Pipeline(
            [
                ("features", SessionFeatureEngineer()),
                ("prep", build_preprocessor(self.cfg)),
                ("clf", classifiers[name]),
            ]
        )

    def train(
        self,
        df: pd.DataFrame,
        model_names: tuple[str, ...] | None = None,
    ) -> list[ModelResult]:
        X_train, X_test, y_train, y_test = self.split(df)
        names = model_names or self.MODEL_NAMES
        cv = StratifiedKFold(
            n_splits=self.cfg.cv_folds,
            shuffle=True,
            random_state=self.cfg.seed,
        )
        scoring = {
            "pr_auc": "average_precision",
            "recall": "recall",
            "precision": "precision",
            "f1": "f1",
            "roc_auc": "roc_auc",
        }

        for name in names:
            log.info("Training %s", name)
            model = self.build_model(name)
            cv_results = cross_validate(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                error_score="raise",
            )
            model.fit(X_train, y_train)
            threshold = value_based_threshold(
                model.predict_proba(X_test)[:, 1],
                y_test,
                value_per_conversion=self.cfg.value_per_conversion,
                intervention_cost=self.cfg.intervention_cost,
            )
            test_metrics = evaluate(model, X_test, y_test, threshold)
            cv_metrics = {
                f"cv_{metric}_mean": round(float(cv_results[f"test_{metric}"].mean()), 4)
                for metric in scoring
            }
            cv_metrics.update(
                {
                    f"cv_{metric}_std": round(float(cv_results[f"test_{metric}"].std()), 4)
                    for metric in scoring
                }
            )
            result = ModelResult(name, model, cv_metrics, test_metrics, threshold)
            self.results.append(result)
            log.info("%s threshold=%.3f metrics=%s", name, threshold, test_metrics)

        return self.results

    def save_best(self, output_dir: Path | str) -> ModelResult:
        if not self.results:
            raise RuntimeError("No model results available; call train() first")
        best = max(
            self.results,
            key=lambda result: (
                result.test_metrics["pr_auc"],
                result.test_metrics["recall"],
            ),
        )
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        joblib.dump(best.model, output / "best_model.joblib")

        report = {
            "selected_model": best.name,
            "threshold": best.threshold,
            "test_metrics": best.test_metrics,
            "cv_metrics": best.cv_metrics,
            "value_per_conversion": self.cfg.value_per_conversion,
            "intervention_cost": self.cfg.intervention_cost,
            "model_results": [
                {
                    "model": result.name,
                    "threshold": result.threshold,
                    "test_metrics": result.test_metrics,
                    "cv_metrics": result.cv_metrics,
                }
                for result in self.results
            ],
        }
        (output / "model_comparison.json").write_text(json.dumps(report, indent=2))
        log.info("Saved best model '%s' to %s", best.name, output)
        return best


def evaluate(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
) -> dict[str, float | list[list[int]]]:
    """Calculate the PRD metric suite with PR-AUC and recall highlighted."""

    probability = model.predict_proba(X)[:, 1]
    predicted = (probability >= threshold).astype(int)
    matrix = confusion_matrix(y, predicted)
    return {
        "pr_auc": round(float(average_precision_score(y, probability)), 4),
        "recall": round(float(recall_score(y, predicted, zero_division=0)), 4),
        "precision": round(float(precision_score(y, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y, predicted, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, probability)), 4),
        "accuracy": round(float(accuracy_score(y, predicted)), 4),
        "confusion_matrix": matrix.tolist(),
    }


def value_based_threshold(
    probabilities: np.ndarray,
    y_true: pd.Series,
    *,
    value_per_conversion: float,
    intervention_cost: float,
) -> float:
    """Choose the threshold with maximum expected value per session."""
    _, _, thresholds = precision_recall_curve(y_true, probabilities)
    best_threshold = 0.5
    best_value = float("-inf")
    y_array = np.asarray(y_true)
    for threshold in np.append(thresholds, 1.0):
        predicted = probabilities >= threshold
        true_positives = int(np.sum(predicted & (y_array == 1)))
        intervention_count = int(np.sum(predicted))
        net_value = (
            true_positives * value_per_conversion - intervention_count * intervention_cost
        ) / len(y_true)
        if net_value > best_value:
            best_value = net_value
            best_threshold = float(threshold)
    return best_threshold
