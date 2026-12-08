# User guide

## Local setup

Use Python 3.11 for the complete pinned environment (including native optional model packages).
The currently used Python 3.15 environment supports the tests and serving fallback paths, but
optional CatBoost, MLflow/PyArrow, and LIME may not have compatible prebuilt wheels.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.models.train_baseline
uvicorn src.api.app:app --reload
```

The project ships the dataset and a saved selected artifact. Baseline training is optional when
using those checked-in artifacts. `pytest -q`, `ruff check .`, and `black --check .` run local
quality checks.

## Dashboard

Start the API, then in another terminal run:

```bash
streamlit run dashboard/app.py
```

Open <http://localhost:8501>. The sidebar links to project overview, live scoring, funnel/cohort
analytics, model comparison, explainability, and system/performance. Live scoring calls the API;
the dashboard does not train models.

## Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

The API is available at <http://localhost:8000/docs> and the dashboard at
<http://localhost:8501>. Stop with `docker compose down`.

## AWS deployment notes

See the step-by-step [AWS deployment outline](aws_deploy.md) for ECR commands and ECS/EC2 notes.
Configure health checks against `/health`, CPU/memory limits, log forwarding to CloudWatch, IAM
roles, TLS, and secrets through AWS-managed secret storage. No cloud resources or costs are created
by this repository.

Do not expose an unauthenticated scoring endpoint publicly without adding authentication, rate
limits, and an abuse/privacy review.
