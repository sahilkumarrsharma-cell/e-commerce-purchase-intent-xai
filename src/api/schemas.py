"""Pydantic prediction schemas derived from project configuration."""

from __future__ import annotations

from pydantic import BaseModel, Field, create_model

from src.config.settings import Settings

INTEGER_CATEGORICALS = {"OperatingSystems", "Browser", "Region", "TrafficType"}


def build_session_schema(cfg: Settings) -> type[BaseModel]:
    """Create a serving-time payload model from the configured feature groups."""

    fields: dict[str, tuple[type, object]] = {}
    for name in cfg.columns.log_numeric + cfg.columns.plain_numeric:
        fields[name] = (float, Field(..., ge=0.0))
    for name in cfg.columns.categorical:
        field_type = int if name in INTEGER_CATEGORICALS else str
        fields[name] = (
            field_type,
            Field(..., ge=0) if field_type is int else Field(..., min_length=1),
        )
    for name in cfg.columns.binary:
        fields[name] = (int, Field(..., ge=0, le=1))

    session_schema = create_model("SessionPayload", __base__=BaseModel, **fields)

    def to_frame(self) -> object:
        import pandas as pd

        return pd.DataFrame([self.model_dump()])

    session_schema.to_frame = to_frame
    return session_schema
