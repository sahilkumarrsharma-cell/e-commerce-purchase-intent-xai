"""Six-section analyst dashboard for purchase-intent predictions."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config.settings import Settings, load_settings
from src.data.loader import load_data
from src.explain.explainer import XAIEngine

API_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
SECTIONS = (
    "Project overview",
    "Live session scoring",
    "Funnel & cohort analytics",
    "Model comparison",
    "Explainability",
    "System & performance",
)


@st.cache_resource
def get_settings() -> Settings:
    """Cache settings for the dashboard process."""
    return load_settings()


@st.cache_data
def get_data() -> pd.DataFrame:
    """Cache the immutable analytics dataset for the dashboard process."""
    return load_data(get_settings())


@st.cache_resource
def get_xai_engine() -> XAIEngine:
    """Load the selected model and initialize explainers once."""
    import joblib

    cfg = get_settings()
    model_path = cfg.model_dir / "best_model.joblib"
    if not model_path.exists():
        model_path = cfg.model_dir / "baseline_logreg.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"No saved model artifact found in {cfg.model_dir}")
    model = joblib.load(model_path)
    return XAIEngine(model, get_data(), cfg)


def _session_form(cfg: Settings, sample: pd.Series) -> dict[str, Any]:
    """Render a form whose fields follow the configured raw feature schema."""
    values: dict[str, Any] = {}
    with st.form("session_scoring_form"):
        st.caption("Enter one session. Input is sent to the prediction API.")
        numeric_columns = cfg.columns.log_numeric + cfg.columns.plain_numeric
        columns = st.columns(2)
        for index, name in enumerate(numeric_columns):
            default = float(sample[name])
            values[name] = columns[index % 2].number_input(
                name,
                min_value=0.0,
                value=max(0.0, default),
                format="%.4f",
                key=f"input_{name}",
            )
        for index, name in enumerate(cfg.columns.categorical):
            if name in {"OperatingSystems", "Browser", "Region", "TrafficType"}:
                options = sorted({int(item) for item in get_data()[name].dropna().unique()})
                current = int(sample[name])
                default_index = options.index(current) if current in options else 0
                values[name] = columns[index % 2].selectbox(
                    name,
                    options=options,
                    index=default_index,
                    key=f"input_{name}",
                )
            else:
                options = sorted(str(item) for item in get_data()[name].dropna().unique())
                current = str(sample[name])
                default_index = options.index(current) if current in options else 0
                values[name] = columns[index % 2].selectbox(
                    name,
                    options=options,
                    index=default_index,
                    key=f"input_{name}",
                )
        for name in cfg.columns.binary:
            values[name] = st.selectbox(name, options=[0, 1], index=int(sample[name]))
        submitted = st.form_submit_button("Score session", type="primary")
    return values if submitted else {}


def _overview(df: pd.DataFrame, cfg: Settings) -> None:
    st.title("Purchase Intent XAI")
    st.write(
        "Explore session-level purchase likelihood, evaluate model performance, and inspect "
        "the behaviours contributing to each score."
    )
    converted = int(df[cfg.target].sum())
    metric_cols = st.columns(4)
    metric_cols[0].metric("Sessions", f"{len(df):,}")
    metric_cols[1].metric("Conversion rate", f"{df[cfg.target].mean():.1%}")
    metric_cols[2].metric("Converted sessions", f"{converted:,}")
    metric_cols[3].metric("Model", _selected_model(cfg))
    st.info(
        "Scores estimate association, not causal impact. PageValues may be available only late "
        "in a session; verify prediction-time availability before using these scores."
    )


def _selected_model(cfg: Settings) -> str:
    import json

    report_path = cfg.model_dir / "model_comparison.json"
    if report_path.exists():
        return str(json.loads(report_path.read_text()).get("selected_model", "saved model"))
    return "baseline logistic regression"


def _live_scoring(df: pd.DataFrame, cfg: Settings) -> None:
    st.header("Live session scoring")
    row_index = st.selectbox("Prefill from sample session", options=range(min(len(df), 200)))
    values = _session_form(cfg, df.iloc[int(row_index)])
    if not values:
        return
    try:
        response = requests.post(f"{API_URL}/predict", json=values, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        st.error(f"Prediction API request failed ({API_URL}): {exc}")
        return
    result = response.json()
    metrics = st.columns(3)
    metrics[0].metric("Purchase probability", f"{result['conversion_probability']:.1%}")
    metrics[1].metric("Decision", result["prediction"].replace("_", " ").title())
    metrics[2].metric("Confidence", result["confidence"].title())
    st.subheader("Top contributing behaviours")
    st.dataframe(pd.DataFrame(result["top_contributing_features"]), hide_index=True)


def _analytics(df: pd.DataFrame, cfg: Settings) -> None:
    st.header("Funnel & cohort analytics")
    month_order = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "June",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    month_summary = (
        df.groupby("Month", observed=True)[cfg.target]
        .agg(sessions="size", conversions="sum", conversion_rate="mean")
        .reset_index()
    )
    month_summary["Month"] = pd.Categorical(
        month_summary["Month"], categories=month_order, ordered=True
    )
    month_summary = month_summary.sort_values("Month")
    chart_col, cohort_col = st.columns(2)
    chart_col.plotly_chart(
        px.line(
            month_summary,
            x="Month",
            y="conversion_rate",
            markers=True,
            title="Conversion rate by month",
        ),
        use_container_width=True,
    )

    visitor_summary = (
        df.groupby("VisitorType", observed=True)[cfg.target]
        .agg(sessions="size", conversions="sum", conversion_rate="mean")
        .reset_index()
        .sort_values("conversion_rate", ascending=False)
    )
    cohort_col.plotly_chart(
        px.bar(
            visitor_summary,
            x="VisitorType",
            y="conversion_rate",
            color="VisitorType",
            hover_data=["sessions", "conversions"],
            title="Visitor cohort conversion rate",
        ),
        use_container_width=True,
    )

    funnel = pd.DataFrame(
        {
            "stage": ["All sessions", "Product engagement", "Converted"],
            "sessions": [
                len(df),
                int((df["ProductRelated"] > 0).sum()),
                int(df[cfg.target].sum()),
            ],
        }
    )
    st.plotly_chart(
        px.funnel(funnel, x="sessions", y="stage", title="Observed session funnel"),
        use_container_width=True,
    )
    st.caption(
        "The funnel stages describe observed counts, not a causal or strictly sequential "
        "checkout funnel."
    )


def _model_comparison(cfg: Settings) -> None:
    import json

    st.header("Model comparison")
    report_path = cfg.model_dir / "model_comparison.json"
    if not report_path.exists():
        st.warning("No model comparison report found. Train models before opening this view.")
        return
    report = json.loads(report_path.read_text())
    st.metric("Selected model", report["selected_model"])
    st.metric("Operating threshold", f"{report['threshold']:.3f}")
    model_results = report.get("model_results") or [
        {
            "model": report["selected_model"],
            "threshold": report["threshold"],
            "test_metrics": report.get("test_metrics", {}),
            "cv_metrics": report.get("cv_metrics", {}),
        }
    ]
    comparison = pd.DataFrame(
        [
            {
                "model": result["model"],
                "threshold": result["threshold"],
                **{
                    key: value
                    for key, value in result.get("test_metrics", {}).items()
                    if isinstance(value, (int, float))
                },
                **{
                    key: value
                    for key, value in result.get("cv_metrics", {}).items()
                    if isinstance(value, (int, float))
                },
            }
            for result in model_results
        ]
    )
    primary_metrics = [
        metric
        for metric in ("pr_auc", "recall", "precision", "f1", "roc_auc")
        if metric in comparison
    ]
    st.dataframe(comparison, hide_index=True)
    if primary_metrics:
        chart_data = comparison.melt(
            id_vars="model",
            value_vars=primary_metrics,
            var_name="metric",
            value_name="score",
        )
        st.plotly_chart(
            px.bar(
                chart_data,
                x="model",
                y="score",
                color="metric",
                barmode="group",
                title="Test-set model comparison",
            ),
            use_container_width=True,
        )
    st.caption("PR-AUC and class-1 recall are the primary comparison metrics.")


def _explainability(df: pd.DataFrame, cfg: Settings) -> None:
    st.header("Explainability")
    try:
        engine = get_xai_engine()
    except (FileNotFoundError, ImportError, ValueError) as exc:
        st.error(f"Could not load explanation engine: {exc}")
        return
    global_values = pd.DataFrame(engine.global_importance(top_n=15))
    st.subheader("Global feature importance")
    st.plotly_chart(
        px.bar(
            global_values.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            title="Model-based global importance",
        ),
        use_container_width=True,
    )
    sample_index = st.selectbox("Local explanation session", options=range(min(len(df), 200)))
    sample = df[cfg.columns.all_features].iloc[[int(sample_index)]]
    st.subheader("Local contributions")
    st.dataframe(
        pd.DataFrame([item.__dict__ for item in engine.shap_local(sample, top_n=10)]),
        hide_index=True,
    )
    st.caption(
        "Local contributions show model associations, not causal effects. For a live score, "
        "the API provides the same local explanation alongside its probability."
    )


def _system_metrics(df: pd.DataFrame, cfg: Settings) -> None:
    import json

    st.header("System & performance")
    report_path = cfg.model_dir / "model_comparison.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        test = report.get("test_metrics", {})
        cv = report.get("cv_metrics", {})
        cols = st.columns(4)
        cols[0].metric("Test PR-AUC", test.get("pr_auc", "N/A"))
        cols[1].metric("Test recall", test.get("recall", "N/A"))
        cols[2].metric("CV PR-AUC mean", cv.get("cv_pr_auc_mean", "N/A"))
        cols[3].metric("Threshold", f"{report.get('threshold', cfg.threshold):.3f}")
    else:
        st.warning("No model comparison metrics are available.")
    st.write(
        {
            "dataset_rows": len(df),
            "feature_count": len(cfg.columns.all_features),
            "dataset_path": str(cfg.data_path),
            "model_directory": str(cfg.model_dir),
            "prediction_api": API_URL,
        }
    )
    try:
        health = requests.get(f"{API_URL}/health", timeout=3)
        st.success(f"Prediction API: {health.status_code} ({health.json().get('status')})")
    except requests.RequestException as exc:
        st.warning(f"Prediction API is not reachable: {exc}")


def main() -> None:
    st.set_page_config(page_title="Purchase Intent XAI", page_icon="🛒", layout="wide")
    cfg = get_settings()
    df = get_data()
    section = st.sidebar.radio("Dashboard sections", SECTIONS)
    if section == SECTIONS[0]:
        _overview(df, cfg)
    elif section == SECTIONS[1]:
        _live_scoring(df, cfg)
    elif section == SECTIONS[2]:
        _analytics(df, cfg)
    elif section == SECTIONS[3]:
        _model_comparison(cfg)
    elif section == SECTIONS[4]:
        _explainability(df, cfg)
    else:
        _system_metrics(df, cfg)


if __name__ == "__main__":
    main()
