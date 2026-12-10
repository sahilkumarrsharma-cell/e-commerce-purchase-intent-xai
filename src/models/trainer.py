"""Reusable six-model training, evaluation, thresholding, and persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config.settings import Settings, load_settings
from src.features.engineering import SessionFeatureEngineer
from src.preprocessing.pipeline import build_preprocessor
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ModelResult:
    name: str
    model: Pipeline
    cv_metrics: dict[str, float | list[list[int]]]
    test_metrics: dict[str, float | list[list[int]]]
    threshold: float
    best_params: dict[str, Any] | None = None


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
    TUNING_GRIDS: ClassVar[dict[str, dict[str, list[Any]]]] = {
        "logistic_regression": {"clf__C": [0.1, 1.0, 10.0]},
        "decision_tree": {
            "clf__max_depth": [None, 12, 24],
            "clf__min_samples_leaf": [1, 5],
        },
        "random_forest": {
            "clf__max_depth": [None, 16],
            "clf__min_samples_leaf": [1, 3],
        },
        "xgboost": {
            "clf__max_depth": [4, 6],
            "clf__learning_rate": [0.03, 0.05],
        },
        "lightgbm": {
            "clf__num_leaves": [15, 31],
            "clf__learning_rate": [0.03, 0.05],
        },
        "catboost": {
            "clf__depth": [4, 6],
            "clf__learning_rate": [0.03, 0.05],
        },
    }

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
            except Exception as exc:
                raise RuntimeError(
                    "Could not load XGBoost. Verify the package and native OpenMP runtime "
                    "are installed (libomp on macOS, libgomp on Linux)."
                ) from exc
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
            except Exception as exc:
                raise RuntimeError(
                    "Could not load LightGBM. Verify the package and native OpenMP runtime "
                    "are installed (libomp on macOS, libgomp on Linux)."
                ) from exc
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
            except Exception as exc:
                raise RuntimeError(
                    "Could not load CatBoost. Verify its package and native dependencies "
                    "are installed for this platform."
                ) from exc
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
        names = model_names if model_names is not None else self.MODEL_NAMES
        cv = StratifiedKFold(
            n_splits=self.cfg.cv_folds,
            shuffle=True,
            random_state=self.cfg.seed,
        )
        for name in names:
            log.info("Training %s", name)
            model = self.build_model(name)
            out_of_fold_probability, fold_probabilities, fold_targets = (
                cross_validated_probabilities(model, X_train, y_train, cv)
            )
            threshold = value_based_threshold(
                out_of_fold_probability,
                y_train,
                value_per_conversion=self.cfg.value_per_conversion,
                intervention_cost=self.cfg.intervention_cost,
            )
            cv_metrics = summarize_cross_validation(
                y_train, out_of_fold_probability, fold_targets, fold_probabilities, threshold
            )
            model.fit(X_train, y_train)
            test_metrics = evaluate(model, X_test, y_test, threshold)
            result = ModelResult(name, model, cv_metrics, test_metrics, threshold)
            self.results.append(result)
            log.info("%s threshold=%.3f metrics=%s", name, threshold, test_metrics)

        self._tune_top_models(X_train, X_test, y_train, y_test, cv)
        return self.results

    def _tune_top_models(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        cv: StratifiedKFold,
    ) -> None:
        """Tune the top CV candidates without consulting the held-out test set."""

        candidates = sorted(
            self.results,
            key=lambda result: (
                float(result.cv_metrics["cv_pr_auc_mean"]),
                float(result.cv_metrics["cv_recall_mean"]),
            ),
            reverse=True,
        )[: self.cfg.tune_top_models]
        inner_cv = StratifiedKFold(
            n_splits=min(3, self.cfg.cv_folds),
            shuffle=True,
            random_state=self.cfg.seed,
        )
        for candidate in candidates:
            log.info("Tuning %s using stratified CV", candidate.name)
            nested_oof_probability = np.empty(len(y_train), dtype=float)
            fold_probabilities: list[np.ndarray] = []
            fold_targets: list[pd.Series] = []
            for fold_train, fold_validation in cv.split(X_train, y_train):
                fold_search = GridSearchCV(
                    estimator=clone(candidate.model),
                    param_grid=self.TUNING_GRIDS[candidate.name],
                    scoring="average_precision",
                    cv=inner_cv,
                    n_jobs=1,
                    refit=True,
                    error_score="raise",
                )
                fold_search.fit(X_train.iloc[fold_train], y_train.iloc[fold_train])
                fold_probability = fold_search.best_estimator_.predict_proba(
                    X_train.iloc[fold_validation]
                )[:, 1]
                nested_oof_probability[fold_validation] = fold_probability
                fold_probabilities.append(fold_probability)
                fold_targets.append(y_train.iloc[fold_validation])

            threshold = value_based_threshold(
                nested_oof_probability,
                y_train,
                value_per_conversion=self.cfg.value_per_conversion,
                intervention_cost=self.cfg.intervention_cost,
            )
            cv_metrics = summarize_cross_validation(
                y_train,
                nested_oof_probability,
                fold_targets,
                fold_probabilities,
                threshold,
            )
            search = GridSearchCV(
                estimator=candidate.model,
                param_grid=self.TUNING_GRIDS[candidate.name],
                scoring="average_precision",
                cv=inner_cv,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            search.fit(X_train, y_train)
            tuned_model = search.best_estimator_
            tuned_result = ModelResult(
                name=candidate.name,
                model=tuned_model,
                cv_metrics=cv_metrics,
                test_metrics=evaluate(tuned_model, X_test, y_test, threshold),
                threshold=threshold,
                best_params=search.best_params_,
            )
            result_index = next(
                index for index, result in enumerate(self.results) if result is candidate
            )
            self.results[result_index] = tuned_result
            log.info(
                "Tuned %s best_params=%s cv_pr_auc=%.4f",
                candidate.name,
                search.best_params_,
                tuned_result.cv_metrics["cv_pr_auc_mean"],
            )

    def save_best(self, output_dir: Path | str) -> ModelResult:
        if not self.results:
            raise RuntimeError("No model results available; call train() first")
        best = max(
            self.results,
            key=lambda result: (
                result.cv_metrics["cv_pr_auc_mean"],
                result.cv_metrics["cv_recall_mean"],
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
                    "best_params": result.best_params,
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
    return evaluate_probabilities(y, probability, threshold)


def evaluate_probabilities(
    y: pd.Series,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, float | list[list[int]]]:
    """Evaluate probabilities at an explicit threshold without fitting a model."""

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


def cross_validated_probabilities(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> tuple[np.ndarray, list[np.ndarray], list[pd.Series]]:
    """Generate out-of-fold probabilities without fitting on validation rows."""

    out_of_fold_probability = np.empty(len(y), dtype=float)
    fold_probabilities: list[np.ndarray] = []
    fold_targets: list[pd.Series] = []
    for fold_train, fold_validation in cv.split(X, y):
        fold_model = clone(model)
        fold_model.fit(X.iloc[fold_train], y.iloc[fold_train])
        fold_probability = fold_model.predict_proba(X.iloc[fold_validation])[:, 1]
        out_of_fold_probability[fold_validation] = fold_probability
        fold_probabilities.append(fold_probability)
        fold_targets.append(y.iloc[fold_validation])
    return out_of_fold_probability, fold_probabilities, fold_targets


def summarize_cross_validation(
    y: pd.Series,
    out_of_fold_probability: np.ndarray,
    fold_targets: list[pd.Series],
    fold_probabilities: list[np.ndarray],
    threshold: float,
) -> dict[str, float | list[list[int]]]:
    """Summarize thresholded fold metrics and aggregate out-of-fold confusion counts."""

    metrics = ("pr_auc", "recall", "precision", "f1", "roc_auc", "accuracy")
    fold_results = [
        evaluate_probabilities(target, probability, threshold)
        for target, probability in zip(fold_targets, fold_probabilities)
    ]
    summary: dict[str, float | list[list[int]]] = {
        f"cv_{metric}_mean": round(
            float(np.mean([float(fold[metric]) for fold in fold_results])),
            4,
        )
        for metric in metrics
    }
    summary.update(
        {
            f"cv_{metric}_std": round(
                float(np.std([float(fold[metric]) for fold in fold_results], ddof=1)),
                4,
            )
            for metric in metrics
        }
    )
    summary["cv_confusion_matrix"] = confusion_matrix(
        y,
        out_of_fold_probability >= threshold,
    ).tolist()
    return summary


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


def main() -> None:
    """Train all configured candidates, save the selected pipeline, and track the runs."""

    from src.data.loader import load_data
    from src.models.mlflow_tracking import log_results

    cfg = load_settings()
    trainer = ModelTrainer(cfg)
    results = trainer.train(load_data(cfg))
    best = trainer.save_best(cfg.model_dir)
    run_id = log_results(results, cfg)
    log.info(
        "Training complete: selected=%s threshold=%.4f mlflow_run=%s",
        best.name,
        best.threshold,
        run_id,
    )


if __name__ == "__main__":
    main()
