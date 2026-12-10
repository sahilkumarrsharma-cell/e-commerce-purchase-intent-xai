# E-Commerce Purchase-Intent Prediction with Explainable AI

An end-to-end purchase-intent system with reproducible training, SHAP explanations, a FastAPI
scoring service, and a Streamlit analytics dashboard.

## Project status

- [x] Week 1: configuration, logging, validated data loader, preprocessing, baseline, tests, CI, EDA
- [x] Week 2: behavioural features, six-model trainer, out-of-fold threshold, comparison artifacts
- [x] Week 3: SHAP, optional LIME/fallback, model card, FastAPI service
- [x] Week 4: six-section dashboard, Docker Compose, CI image builds, AWS notes, user/API docs
- [ ] Manual submission: run full six-model training, record a 3–5 minute walkthrough, and confirm CI

Optional training dependencies may not all install on Python 3.15/macOS. The baseline and serving
paths remain usable without CatBoost, MLflow, or LIME. Python 3.11 is recommended for the full
pinned dependency set and Docker images.

## Run from a clean checkout

Python 3.11 recommended:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.models.trainer
uvicorn src.api.app:app --reload
```

Open <http://127.0.0.1:8000/docs>. In another terminal, with the same environment active:

```bash
streamlit run dashboard/app.py
```

Open <http://localhost:8501>. The dashboard calls the API for live session scoring and does not
retrain. Prebuilt model artifacts are included under `models/`.

The full trainer compares all six configured estimators, tunes the two strongest candidates using
stratified CV, selects the threshold from out-of-fold training predictions, saves the selected
pipeline and comparison report, and logs/registers the selected model in MLflow. It can take
several minutes. The MLflow SQLite database and artifacts are stored locally and ignored by Git.
For a quick Logistic Regression serving smoke test, run `python -m src.models.train_baseline`.
On macOS, install the OpenMP runtime before training boosted models with `brew install libomp`.
Inspect experiments with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

The API is at <http://localhost:8000/docs>; the dashboard is at <http://localhost:8501>. Stop
services with `docker compose down`.

## Model workflow

`notebooks/02_features.ipynb`, `03_modeling.ipynb`, and `04_xai.ipynb` document feature selection,
model comparison, and explanations. The shared implementation lives in `src/`. `ModelTrainer`
compares six estimators, computes stratified CV metrics, selects a value-based threshold, and saves
the selected pipeline plus `models/model_comparison.json`. Model selection uses cross-validation
metrics; the held-out test set is reserved for final evaluation. Native learner import failures are reported with actionable
runtime dependency guidance rather than silently substituting another model.

## Engineering checks

```bash
pytest -q
ruff check .
black --check .
```

GitHub Actions runs those checks and builds both service images. Read [docs/user_guide.md](docs/user_guide.md)
for local, Docker, and AWS-oriented instructions; [docs/api.md](docs/api.md) for the API schema;
and [docs/model_card.md](docs/model_card.md) for intended use and limitations.

## Key decisions and responsible use

- OperatingSystems, Browser, Region, and TrafficType are categorical identifiers.
- Preprocessing is fitted inside the sklearn pipeline and reused at serving time.
- PR-AUC and class-1 recall lead evaluation because conversions are the minority class.
- The operating threshold is based on configured conversion value and intervention cost.
- `use_page_values` in `src/config/config.yaml` supports an ablation. PageValues may be a late
  session signal and should not be used for earlier scoring unless it is available at that time.
- Scores are associations, not causal effects or guaranteed outcomes. Do not use the model to
  identify or profile individuals.

## Architecture

See [architecture](docs/architecture.md) and [workflow](docs/workflow.md) diagrams.
