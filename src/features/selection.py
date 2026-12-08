"""Feature-importance and permutation-selection helpers."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline


def permutation_feature_importance(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: Iterable[str],
    *,
    random_state: int = 42,
) -> pd.DataFrame:
    """Measure held-out importance by permuting source columns."""

    result = permutation_importance(
        model,
        X,
        y,
        scoring="average_precision",
        n_repeats=5,
        random_state=random_state,
        n_jobs=-1,
    )
    names = list(feature_names)
    if len(names) != len(result.importances_mean):
        names = [str(i) for i in range(len(result.importances_mean))]
    return pd.DataFrame(
        {
            "feature": names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
