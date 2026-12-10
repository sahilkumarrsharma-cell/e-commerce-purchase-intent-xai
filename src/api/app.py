"""FastAPI application for purchase-intent prediction and explanations."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import joblib
from fastapi import Body, FastAPI, HTTPException, Request, Response
from pydantic import ValidationError

from src.api.schemas import build_session_schema
from src.config.settings import load_settings
from src.data.loader import load_data
from src.explain.explainer import Explanation, XAIEngine
from src.utils.logging_utils import get_logger

log = get_logger(__name__)
PAYLOAD_BODY = Body(...)


def _confidence(probability: float) -> str:
    if probability >= 0.8 or probability <= 0.2:
        return "high"
    if 0.35 <= probability <= 0.65:
        return "medium"
    return "moderate"


def create_app() -> FastAPI:
    cfg = load_settings()
    SessionPayload = build_session_schema(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        model_path = cfg.model_dir / "best_model.joblib"
        if not model_path.exists():
            model_path = cfg.model_dir / "baseline_logreg.joblib"
        if not model_path.exists():
            raise RuntimeError(
                f"No saved model found. Train a model before starting the API: {model_path}"
            )

        model = joblib.load(model_path)
        background = load_data(cfg)
        explainer = XAIEngine(model, background, cfg)
        comparison_path = cfg.model_dir / "model_comparison.json"
        threshold = cfg.threshold
        if comparison_path.exists():
            threshold = float(json.loads(comparison_path.read_text()).get("threshold", threshold))

        app.state.model = model
        app.state.explainer = explainer
        app.state.threshold = threshold
        app.state.cfg = cfg
        log.info("API loaded model %s with threshold %.3f", model_path.name, threshold)
        yield

    app = FastAPI(
        title="Purchase Intent XAI API",
        description="Conversion probability and explanation API",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def log_request(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = str(uuid.uuid4())
        started = time.perf_counter()
        response: Response | None = None
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            log.info(
                json.dumps(
                    {
                        "event": "http_request",
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": response.status_code if response is not None else 500,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                    },
                    separators=(",", ":"),
                )
            )

    app.add_api_route("/health", lambda: {"status": "ok", "model_loaded": True}, methods=["GET"])

    @app.post("/predict")
    def predict(
        request: Request,
        payload: dict[str, Any] = PAYLOAD_BODY,
    ) -> dict[str, Any]:
        try:
            session_payload = SessionPayload.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        session = session_payload.to_frame()
        probability = float(request.app.state.model.predict_proba(session)[0, 1])
        threshold = float(request.app.state.threshold)
        outcome = "purchase" if probability >= threshold else "no_purchase"
        explanations: list[Explanation] = request.app.state.explainer.shap_local(session, top_n=5)
        lime_explanations: list[Explanation] = request.app.state.explainer.lime_local(
            session,
            top_n=5,
        )
        return {
            "prediction": outcome,
            "conversion_probability": round(probability, 6),
            "confidence": _confidence(probability),
            "top_contributing_features": [
                {
                    "feature": item.feature,
                    "impact": item.impact,
                    "direction": item.direction,
                }
                for item in explanations
            ],
            "lime_contributions": [
                {
                    "feature": item.feature,
                    "impact": item.impact,
                    "direction": item.direction,
                }
                for item in lime_explanations
            ],
        }

    app.state.SessionPayload = SessionPayload
    return app


app = create_app()
