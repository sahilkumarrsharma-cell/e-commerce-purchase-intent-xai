"""Reusable preprocessing: one ColumnTransformer, fitted per CV fold / on train only."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config.settings import Settings


def build_preprocessor(cfg: Settings) -> ColumnTransformer:
    """Build the (unfitted) preprocessor.

    - skewed numerics: log1p -> StandardScaler
    - bounded rates:   StandardScaler
    - categoricals (incl. int-coded IDs): OneHotEncoder(handle_unknown='ignore')
    - binary flags:    passed through
    """
    c = cfg.columns
    engineered_numeric = c.engineered
    log_scale = Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("log_num", log_scale, c.log_numeric),
            ("num", StandardScaler(), c.plain_numeric),
            ("engineered", StandardScaler(), engineered_numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), c.categorical),
            ("bin", "passthrough", c.binary),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
