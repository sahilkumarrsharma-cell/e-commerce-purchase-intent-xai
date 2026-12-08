"""Optional MLflow experiment logging for model comparisons."""

from __future__ import annotations

from collections.abc import Iterable

from src.config.settings import Settings
from src.models.trainer import ModelResult
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def log_results(
    results: Iterable[ModelResult],
    cfg: Settings,
    *,
    experiment_name: str = "purchase-intent-model-comparison",
) -> str | None:
    """Log all model runs to MLflow when the package and backend are available."""

    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        log.warning("MLflow is not installed; experiment logging was skipped")
        return None

    mlflow.set_experiment(experiment_name)
    run_ids: list[str] = []
    for result in results:
        with mlflow.start_run(run_name=result.name) as run:
            mlflow.log_params(
                {
                    "model": result.name,
                    "seed": cfg.seed,
                    "test_size": cfg.test_size,
                    "cv_folds": cfg.cv_folds,
                    "value_per_conversion": cfg.value_per_conversion,
                    "intervention_cost": cfg.intervention_cost,
                }
            )
            numeric_test_metrics = {
                key: float(value)
                for key, value in result.test_metrics.items()
                if isinstance(value, (int, float))
            }
            mlflow.log_metrics(
                {
                    **result.cv_metrics,
                    **numeric_test_metrics,
                    "decision_threshold": result.threshold,
                }
            )
            mlflow.sklearn.log_model(
                result.model,
                artifact_path="model",
                input_example=None,
            )
            run_ids.append(run.info.run_id)
    log.info("Logged %d MLflow runs", len(run_ids))
    return run_ids[0] if run_ids else None
