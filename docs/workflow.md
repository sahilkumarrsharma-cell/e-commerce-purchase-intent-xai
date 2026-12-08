# Workflow

```mermaid
sequenceDiagram
    participant Analyst
    participant UI as Streamlit dashboard
    participant API as FastAPI
    participant Model as Saved model pipeline
    participant XAI as Cached explainer

    Analyst->>UI: Enter session values
    UI->>API: POST /predict
    API->>Model: Predict probability
    Model-->>API: Probability
    API->>XAI: Explain this session
    XAI-->>API: SHAP + LIME/fallback contributions
    API-->>UI: Decision, confidence, contributions
    UI-->>Analyst: Render score and explanation
```

Training is an offline process: validate data, split by a fixed seed, fit preprocessing within
cross-validation folds, compare models using PR-AUC and class-1 recall, select the business-value
threshold, then persist the selected pipeline and report. API and dashboard startup only load
artifacts.
