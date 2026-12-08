"""Data ingestion and validation."""

from __future__ import annotations

import pandas as pd

from src.config.settings import Settings
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when the dataset is missing, malformed, or has unexpected values."""


def load_data(cfg: Settings) -> pd.DataFrame:
    """Load the sessions CSV, validate its schema and return a clean DataFrame."""
    if not cfg.data_path.exists():
        log.error("Dataset not found at %s", cfg.data_path)
        raise FileNotFoundError(f"Dataset not found: {cfg.data_path}")

    df = pd.read_csv(cfg.data_path)
    validate(df, cfg)
    df = df.drop_duplicates().reset_index(drop=True)
    df["Weekend"] = df["Weekend"].astype(int)
    log.info("Loaded %d sessions | conversion rate %.1f%%", len(df), 100 * df[cfg.target].mean())
    return df


def validate(df: pd.DataFrame, cfg: Settings) -> None:
    """Fail loudly on missing columns, nulls, or a non-binary target."""
    # PageValues may be switched off in config, but the raw file must still contain it.
    expected = set(cfg.columns.all_features) | {cfg.target, "PageValues"}
    missing = expected - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing columns: {sorted(missing)}")
    if df[list(expected)].isna().any().any():
        bad = df[list(expected)].isna().sum()
        raise DataValidationError(f"Null values found: {bad[bad > 0].to_dict()}")
    if not set(df[cfg.target].unique()) <= {0, 1}:
        raise DataValidationError(f"Target '{cfg.target}' must be binary 0/1")
