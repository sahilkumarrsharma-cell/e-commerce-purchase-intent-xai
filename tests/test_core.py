import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from src.api.app import create_app
from src.config.settings import load_settings
from src.data.loader import DataValidationError, load_data, validate
from src.explain.explainer import XAIEngine
from src.features.engineering import SessionFeatureEngineer
from src.models.train_baseline import build_model, split
from src.models.trainer import ModelResult, ModelTrainer, value_based_threshold

CFG = load_settings()


def test_loader_reads_expected_shape():
    df = load_data(CFG)
    assert len(df) > 11000 and CFG.target in df.columns


def test_missing_file_raises(tmp_path):
    from dataclasses import replace

    bad = replace(CFG, data_path=tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError):
        load_data(bad)


def test_missing_column_raises():
    df = load_data(CFG).drop(columns=["ExitRates"])
    with pytest.raises(DataValidationError):
        validate(df, CFG)


def test_split_is_reproducible():
    df = load_data(CFG)
    a = split(df, CFG)[1].index
    b = split(df, CFG)[1].index
    assert list(a) == list(b)


def test_pipeline_handles_unseen_category():
    df = load_data(CFG)
    X_tr, X_te, y_tr, _ = split(df, CFG)
    model = build_model(CFG).fit(X_tr, y_tr)
    row = X_te.iloc[[0]].copy()
    row["Region"] = 999  # never seen in training
    p = model.predict_proba(row)[0, 1]
    assert 0.0 <= p <= 1.0


def test_engineered_features_are_meaningful_and_deterministic():
    df = load_data(CFG)
    transformed = SessionFeatureEngineer().fit_transform(df)
    assert "TotalPagesViewed" in transformed
    assert "AverageTimePerPage" in transformed
    assert "ProductEngagementRatio" in transformed
    assert "ReturningVisitor" in transformed
    assert transformed["TotalPagesViewed"].iloc[0] >= 0
    assert transformed["ProductEngagementRatio"].between(0, 1).all()
    assert set(transformed["ReturningVisitor"].unique()) <= {0, 1}


def test_value_based_threshold_is_between_zero_and_one():
    probability = np.array([0.1, 0.4, 0.7, 0.9])
    target = pd.Series([0, 0, 1, 1])
    threshold = value_based_threshold(
        probability,
        target,
        value_per_conversion=50.0,
        intervention_cost=5.0,
    )
    assert 0.0 <= threshold <= 1.0


def test_trainer_supports_required_model_names():
    trainer = ModelTrainer(CFG)
    assert trainer.MODEL_NAMES == (
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
    )


def test_model_comparison_artifact_contains_all_trained_results(tmp_path):
    trainer = ModelTrainer(CFG)
    trainer.results = [
        ModelResult(
            name="logistic_regression",
            model=build_model(CFG),
            cv_metrics={"cv_pr_auc_mean": 0.81, "cv_recall_mean": 0.8},
            test_metrics={
                "pr_auc": 0.64,
                "recall": 0.91,
                "precision": 0.6,
                "f1": 0.72,
                "roc_auc": 0.95,
                "accuracy": 0.88,
                "confusion_matrix": [[100, 10], [5, 20]],
            },
            threshold=0.34,
        ),
        ModelResult(
            name="decision_tree",
            model=build_model(CFG),
            cv_metrics={"cv_pr_auc_mean": 0.63, "cv_recall_mean": 0.7},
            test_metrics={
                "pr_auc": 0.82,
                "recall": 0.7,
                "precision": 0.5,
                "f1": 0.58,
                "roc_auc": 0.8,
                "accuracy": 0.82,
                "confusion_matrix": [[90, 20], [8, 17]],
            },
            threshold=0.5,
        ),
    ]

    best = trainer.save_best(tmp_path)
    report = json.loads((tmp_path / "model_comparison.json").read_text())

    assert best.name == "logistic_regression"
    assert [item["model"] for item in report["model_results"]] == [
        "logistic_regression",
        "decision_tree",
    ]


def test_model_selection_uses_cross_validation_not_test_metrics(tmp_path):
    trainer = ModelTrainer(CFG)
    trainer.results = [
        ModelResult(
            name="high_test_score",
            model=build_model(CFG),
            cv_metrics={"cv_pr_auc_mean": 0.6, "cv_recall_mean": 0.6},
            test_metrics={"pr_auc": 0.99, "recall": 0.99},
            threshold=0.5,
        ),
        ModelResult(
            name="high_cv_score",
            model=build_model(CFG),
            cv_metrics={"cv_pr_auc_mean": 0.8, "cv_recall_mean": 0.7},
            test_metrics={"pr_auc": 0.6, "recall": 0.6},
            threshold=0.5,
        ),
    ]

    assert trainer.save_best(tmp_path).name == "high_cv_score"


def test_threshold_is_selected_from_training_out_of_fold_predictions(monkeypatch):
    import src.models.trainer as trainer_module

    cfg = replace(CFG, tune_top_models=0)
    trainer = ModelTrainer(cfg)
    df = load_data(cfg)
    expected_train_rows = len(trainer.split(df)[2])
    original_threshold = trainer_module.value_based_threshold
    observed: dict[str, int] = {}

    def capture_threshold(probabilities, target, **kwargs):
        observed["probability_rows"] = len(probabilities)
        observed["target_rows"] = len(target)
        return original_threshold(probabilities, target, **kwargs)

    monkeypatch.setattr(trainer_module, "value_based_threshold", capture_threshold)
    monkeypatch.setattr(
        trainer,
        "build_model",
        lambda _: DummyClassifier(strategy="prior"),
    )
    results = trainer.train(df, model_names=("logistic_regression",))

    assert observed == {
        "probability_rows": expected_train_rows,
        "target_rows": expected_train_rows,
    }
    assert len(results) == 1


def test_trainer_tunes_candidate_with_stratified_search():
    cfg = replace(CFG, cv_folds=2, tune_top_models=1)
    trainer = ModelTrainer(cfg)

    results = trainer.train(load_data(cfg), model_names=("logistic_regression",))

    assert results[0].best_params is not None
    assert results[0].best_params["clf__C"] in {0.1, 1.0, 10.0}
    assert results[0].cv_metrics["cv_confusion_matrix"]


def test_mlflow_logs_signed_model_and_registers_selected_model(tmp_path, monkeypatch):
    import mlflow

    from src.models.mlflow_tracking import REGISTERED_MODEL_NAME, log_results

    monkeypatch.chdir(tmp_path)
    cfg = replace(CFG, mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    df = load_data(cfg)
    model = DummyClassifier(strategy="prior").fit(
        df[cfg.columns.all_features],
        df[cfg.target],
    )
    result = ModelResult(
        name="dummy",
        model=model,
        cv_metrics={"cv_pr_auc_mean": 0.2, "cv_recall_mean": 0.1},
        test_metrics={
            "pr_auc": 0.2,
            "recall": 0.1,
            "precision": 0.2,
            "f1": 0.1,
            "roc_auc": 0.5,
            "accuracy": 0.8,
            "confusion_matrix": [[1, 0], [1, 0]],
        },
        threshold=0.5,
    )

    run_id = log_results([result], cfg, experiment_name="mlflow-test")
    client = mlflow.tracking.MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
    registered = client.get_registered_model(REGISTERED_MODEL_NAME)
    version = registered.latest_versions[-1]
    model_info = mlflow.models.get_model_info(f"models:/{REGISTERED_MODEL_NAME}/{version.version}")

    assert version.run_id == run_id
    assert model_info.signature is not None


def test_explanation_outputs():
    df = load_data(CFG)
    model = build_model(CFG).fit(
        df[CFG.columns.all_features].iloc[:800],
        df[CFG.target].iloc[:800],
    )
    engine = XAIEngine(model, df, CFG, background_size=100)
    session = df[CFG.columns.all_features].iloc[[0]]
    shap_output = engine.shap_local(session)
    lime_output = engine.lime_local(session)
    assert shap_output
    assert lime_output


def valid_payload() -> dict:
    df = load_data(CFG)
    row = df.iloc[0]
    payload = {
        name: row[name].item() if hasattr(row[name], "item") else row[name]
        for name in CFG.columns.all_features
    }
    payload["OperatingSystems"] = int(payload["OperatingSystems"])
    payload["Browser"] = int(payload["Browser"])
    payload["Region"] = int(payload["Region"])
    payload["TrafficType"] = int(payload["TrafficType"])
    payload["Weekend"] = int(payload["Weekend"])
    return payload


def test_api_health():
    with TestClient(create_app()) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.headers["x-request-id"]


def test_api_valid_prediction():
    with TestClient(create_app()) as client:
        response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {"purchase", "no_purchase"}
    assert 0.0 <= body["conversion_probability"] <= 1.0
    assert body["confidence"] in {"high", "moderate", "medium", "low"}
    assert body["top_contributing_features"]


def test_api_unseen_category():
    payload = valid_payload()
    payload["Region"] = 999
    with TestClient(create_app()) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_api_invalid_input_returns_422():
    payload = valid_payload()
    payload.pop("ExitRates")
    with TestClient(create_app()) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422
