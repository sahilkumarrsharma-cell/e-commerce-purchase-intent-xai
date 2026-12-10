# Architecture

```mermaid
flowchart LR
    CSV[Session CSV] --> Loader[Validated data loader]
    Config[config.yaml] --> Loader
    Loader --> Engineer[Feature engineering]
    Engineer --> Trainer[Cross-validated model training]
    Trainer --> Pipeline[Saved model + preprocessing]
    Pipeline --> API[FastAPI scoring service]
    Pipeline --> XAI[Cached SHAP / optional LIME]
    API --> Dashboard[Streamlit analyst dashboard]
    XAI --> API
    Loader --> Dashboard
    Trainer --> Metrics[Model comparison metrics]
    Trainer --> MLflow[MLflow runs + registered best model]
    Metrics --> Dashboard
    CI[GitHub Actions] --> Tests[Lint, format, tests, Docker builds]
    Tests --> API
    Tests --> Dashboard
```

The API and dashboard are separate containers, both loading the saved pipeline; neither retrains.
The API owns prediction and local explanation responses. The dashboard calls the API for live
scoring and loads the same saved artifact for cached global and sampled local explainability.

The serving images install separate API and dashboard requirements, sharing only
`requirements-serving-core.txt`, not training-only model libraries. The current selected artifact
is a scikit-learn pipeline, so XGBoost/LightGBM/CatBoost are not required for inference.
`libgomp1` is installed to support compatible native model runtimes if such an artifact is selected
later. LIME is an API-image optional add-on (`requirements-xai.txt`); if its platform wheel is not
available, the API keeps its coefficient-based local explanation fallback.
