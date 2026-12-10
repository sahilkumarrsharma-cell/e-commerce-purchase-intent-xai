"""Typed settings loader for config.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


@dataclass(frozen=True)
class Columns:
    log_numeric: list[str]
    plain_numeric: list[str]
    categorical: list[str]
    binary: list[str]
    engineered: list[str]

    @property
    def all_features(self) -> list[str]:
        return self.log_numeric + self.plain_numeric + self.categorical + self.binary


@dataclass(frozen=True)
class Settings:
    seed: int
    test_size: float
    cv_folds: int
    tune_top_models: int
    threshold: float
    use_page_values: bool
    value_per_conversion: float
    intervention_cost: float
    mlflow_tracking_uri: str
    data_path: Path
    model_dir: Path
    target: str
    columns: Columns


def load_settings(path: Path | str = DEFAULT_CONFIG) -> Settings:
    """Read config.yaml into a typed Settings object."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    cols = raw["columns"]
    if not raw.get("use_page_values", True):
        cols = {**cols, "log_numeric": [c for c in cols["log_numeric"] if c != "PageValues"]}
    mlflow_tracking_uri = raw.get("mlflow_tracking_uri", "sqlite:///mlflow.db")
    if mlflow_tracking_uri.startswith("sqlite:///") and not mlflow_tracking_uri.startswith(
        "sqlite:////"
    ):
        database_path = ROOT / mlflow_tracking_uri.removeprefix("sqlite:///")
        mlflow_tracking_uri = f"sqlite:///{database_path.as_posix()}"
    return Settings(
        seed=raw["seed"],
        test_size=raw["test_size"],
        cv_folds=raw["cv_folds"],
        tune_top_models=int(raw.get("tune_top_models", 2)),
        threshold=raw["threshold"],
        use_page_values=raw["use_page_values"],
        value_per_conversion=float(raw.get("value_per_conversion", 50.0)),
        intervention_cost=float(raw.get("intervention_cost", 5.0)),
        mlflow_tracking_uri=mlflow_tracking_uri,
        data_path=ROOT / raw["paths"]["data"],
        model_dir=ROOT / raw["paths"]["model_dir"],
        target=raw["target"],
        columns=Columns(**cols),
    )
