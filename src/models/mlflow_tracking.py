"""MLflow experiment logging and selected-model registration."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature

from src.config.settings import Settings
from src.data.loader import load_data
from src.models.trainer import ModelResult
from src.utils.logging_utils import get_logger

log = get_logger(__name__)
REGISTERED_MODEL_NAME = "purchase-intent-xai-best"


def log_results(
    results: Iterable[ModelResult],
    cfg: Settings,
    *,
    experiment_name: str = "purchase-intent-model-comparison",
) -> str:
    """Log every model run and register the model selected by cross-validation."""

    model_results = list(results)
    if not model_results:
        raise ValueError("At least one trained model result is required for MLflow logging")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg.mlflow_tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)
    best = max(
        model_results,
        key=lambda result: (
            result.cv_metrics["cv_pr_auc_mean"],
            result.cv_metrics["cv_recall_mean"],
        ),
    )
    sample: pd.DataFrame = load_data(cfg)[cfg.columns.all_features].iloc[:1]
    selected_run_id = ""

    for result in model_results:
        is_selected = result.name == best.name
        signature = infer_signature(sample, result.model.predict(sample))
        with mlflow.start_run(run_name=result.name, experiment_id=experiment.experiment_id) as run:
            params: dict[str, Any] = {
                "model": result.name,
                "seed": cfg.seed,
                "test_size": cfg.test_size,
                "cv_folds": cfg.cv_folds,
                "value_per_conversion": cfg.value_per_conversion,
                "intervention_cost": cfg.intervention_cost,
                "selection_metric": "cv_pr_auc_mean",
            }
            if result.best_params:
                params.update(
                    {f"tuned_{key}": str(value) for key, value in result.best_params.items()}
                )
            mlflow.log_params(params)
            metrics: dict[str, float] = {
                **{
                    key: float(value)
                    for key, value in result.cv_metrics.items()
                    if isinstance(value, (int, float))
                },
                **{
                    f"test_{key}": float(value)
                    for key, value in result.test_metrics.items()
                    if isinstance(value, (int, float))
                },
                "decision_threshold": result.threshold,
            }
            mlflow.log_metrics(metrics)
            mlflow.log_dict(
                {
                    "cross_validation": result.cv_metrics,
                    "test": result.test_metrics,
                    "threshold": result.threshold,
                },
                "evaluation.json",
            )
            model_kwargs: dict[str, Any] = {
                "sk_model": result.model,
                "name": "model",
                "signature": signature,
                "input_example": sample,
            }
            if is_selected:
                model_kwargs["registered_model_name"] = REGISTERED_MODEL_NAME
            mlflow.sklearn.log_model(**model_kwargs)
            if is_selected:
                selected_run_id = run.info.run_id
            log.info(
                "Logged MLflow run %s for %s%s",
                run.info.run_id,
                result.name,
                " (registered best model)" if is_selected else "",
            )

    return selected_run_id
