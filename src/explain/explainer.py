"""Cached SHAP and LIME explanations for the saved purchase-intent pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config.settings import Settings
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Explanation:
    """One local or global explanation result."""

    feature: str
    impact: float
    direction: str


class XAIEngine:
    """Initialize explainers once and reuse them for all prediction requests."""

    def __init__(
        self,
        model: Pipeline,
        background: pd.DataFrame,
        cfg: Settings,
        *,
        background_size: int = 100,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.background = background[cfg.columns.all_features].head(background_size).copy()
        self._shap_explainer: Any | None = None
        self._lime_explainer: Any | None = None
        self._lime_available = True
        self._shap_available = True
        self._initialize()

    def _initialize(self) -> None:
        try:
            import shap

            preprocessor = self.model.named_steps["prep"]
            engineered = self.model.named_steps["features"].transform(self.background)
            transformed = preprocessor.transform(engineered)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()
            classifier = self.model.named_steps["clf"]
            self._shap_explainer = shap.Explainer(classifier, transformed)
            log.info("Initialized SHAP explainer")
        except Exception as exc:  # noqa: BLE001
            self._shap_available = False
            log.warning("SHAP unavailable; using coefficient fallback: %s", exc)

        try:
            from lime.lime_tabular import LimeTabularExplainer

            preprocessor = self.model.named_steps["prep"]
            engineered = self.model.named_steps["features"].transform(self.background)
            transformed = preprocessor.transform(engineered)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()
            self._lime_explainer = LimeTabularExplainer(
                transformed,
                feature_names=list(preprocessor.get_feature_names_out()),
                class_names=["no_purchase", "purchase"],
                mode="classification",
                random_state=self.cfg.seed,
            )
            log.info("Initialized LIME explainer")
        except Exception as exc:  # noqa: BLE001
            self._lime_available = False
            log.warning("LIME unavailable; using local coefficient fallback: %s", exc)

    def global_importance(self, top_n: int = 15) -> list[dict[str, float | str]]:
        """Return model-based or SHAP global importance, without reinitializing."""

        classifier = self.model.named_steps["clf"]
        preprocessor = self.model.named_steps["prep"]
        engineered = self.model.named_steps["features"].transform(self.background)
        transformed = preprocessor.transform(engineered)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        names = list(preprocessor.get_feature_names_out())

        if hasattr(classifier, "coef_"):
            coefficients = np.asarray(classifier.coef_[0])
            mean_importance = np.abs(coefficients * transformed.mean(axis=0))
        elif hasattr(classifier, "feature_importances_"):
            mean_importance = np.abs(np.asarray(classifier.feature_importances_))
        else:
            mean_importance = np.zeros(len(names))

        frame = pd.DataFrame({"feature": names, "importance": mean_importance})
        frame = frame.sort_values("importance", ascending=False).head(top_n)
        return [
            {"feature": str(row.feature), "importance": round(float(row.importance), 6)}
            for row in frame.itertuples(index=False)
        ]

    def _transformed_row(self, session: pd.DataFrame) -> np.ndarray:
        engineered = self.model.named_steps["features"].transform(session)
        transformed = self.model.named_steps["prep"].transform(engineered)
        if hasattr(transformed, "toarray"):
            return transformed.toarray()
        return np.asarray(transformed)

    def shap_local(self, session: pd.DataFrame, top_n: int = 5) -> list[Explanation]:
        """Return SHAP values for one session, or coefficient-based fallback values."""

        transformed = self._transformed_row(session)
        names = list(self.model.named_steps["prep"].get_feature_names_out())
        if self._shap_available and self._shap_explainer is not None:
            try:
                values = self._shap_explainer(transformed)
                impact = np.asarray(values.values[0])
                if impact.ndim == 2:
                    impact = impact[:, 1] if impact.shape[1] > 1 else impact[:, 0]
            except Exception as exc:  # noqa: BLE001
                log.warning("SHAP local explanation failed; using fallback: %s", exc)
                impact = self._coefficient_fallback(transformed, names)
        else:
            impact = self._coefficient_fallback(transformed, names)
        return self._rank_impacts(names, impact, top_n)

    def _coefficient_fallback(
        self,
        transformed: np.ndarray,
        names: list[str],
    ) -> np.ndarray:
        classifier = self.model.named_steps["clf"]
        coefficients = (
            np.asarray(classifier.coef_[0])
            if hasattr(classifier, "coef_")
            else np.zeros(len(names))
        )
        return np.asarray(transformed[0]) * coefficients

    def _rank_impacts(
        self,
        names: list[str],
        impact: np.ndarray,
        top_n: int,
    ) -> list[Explanation]:
        ranked = sorted(
            zip(names, np.asarray(impact).ravel()),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )
        return [
            Explanation(
                feature=str(feature),
                impact=round(float(value), 6),
                direction="increases_purchase" if value > 0 else "decreases_purchase",
            )
            for feature, value in ranked[:top_n]
        ]

    def lime_local(self, session: pd.DataFrame, top_n: int = 5) -> list[Explanation]:
        """Return an independent LIME explanation for one session."""

        transformed = self._transformed_row(session)
        names = list(self.model.named_steps["prep"].get_feature_names_out())
        if self._lime_available and self._lime_explainer is not None:
            try:
                lime_exp = self._lime_explainer.explain_instance(
                    transformed[0],
                    self.model.named_steps["clf"].predict_proba,
                    labels=(1,),
                    num_features=top_n,
                    num_samples=500,
                )
                weights = lime_exp.as_map()[1]
                ranked = sorted(
                    ((names[index], float(weight)) for index, weight in weights),
                    key=lambda item: abs(item[1]),
                    reverse=True,
                )
                return [
                    Explanation(
                        feature=feature,
                        impact=round(weight, 6),
                        direction="increases_purchase" if weight > 0 else "decreases_purchase",
                    )
                    for feature, weight in ranked[:top_n]
                ]
            except Exception as exc:  # noqa: BLE001
                log.warning("LIME local explanation failed; using fallback: %s", exc)

        impact = self._coefficient_fallback(transformed, names)
        return self._rank_impacts(names, impact, top_n)
