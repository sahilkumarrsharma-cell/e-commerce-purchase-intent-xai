"""Behavioural feature engineering for shopping sessions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


@dataclass(frozen=True)
class EngineeredColumns:
    """Names of features added to each shopping session."""

    total_pages: str = "TotalPagesViewed"
    average_page_time: str = "AverageTimePerPage"
    product_engagement_ratio: str = "ProductEngagementRatio"
    returning_visitor: str = "ReturningVisitor"

    @property
    def all_features(self) -> list[str]:
        return [
            self.total_pages,
            self.average_page_time,
            self.product_engagement_ratio,
            self.returning_visitor,
        ]


ENGINEERED_COLUMNS = EngineeredColumns()


class SessionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add explained, ratio-based behavioural features to a session frame."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> SessionFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()

        frame[ENGINEERED_COLUMNS.total_pages] = (
            frame["Administrative"] + frame["Informational"] + frame["ProductRelated"]
        )
        frame[ENGINEERED_COLUMNS.average_page_time] = (
            frame["Administrative_Duration"]
            + frame["Informational_Duration"]
            + frame["ProductRelated_Duration"]
        ) / frame[ENGINEERED_COLUMNS.total_pages].replace(0, np.nan)
        frame[ENGINEERED_COLUMNS.average_page_time] = frame[
            ENGINEERED_COLUMNS.average_page_time
        ].fillna(0.0)

        total_duration = (
            frame["Administrative_Duration"]
            + frame["Informational_Duration"]
            + frame["ProductRelated_Duration"]
        )
        frame[ENGINEERED_COLUMNS.product_engagement_ratio] = frame[
            "ProductRelated_Duration"
        ] / total_duration.replace(0, np.nan)
        frame[ENGINEERED_COLUMNS.product_engagement_ratio] = frame[
            ENGINEERED_COLUMNS.product_engagement_ratio
        ].fillna(0.0)

        frame[ENGINEERED_COLUMNS.returning_visitor] = (
            frame["VisitorType"].astype(str).str.lower().str.startswith("returning")
        ).astype(int)
        return frame
