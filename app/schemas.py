"""Validate the raw inputs expected by the saved prediction pipelines."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.features import TIMESTAMP_FORMATS


class OrderInput(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="forbid")

    restaurant_id: int = Field(gt=0)
    order_ts: str = Field(max_length=19)
    city: str = Field(min_length=1, max_length=80)
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(ge=0)
    rider_load: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str = Field(min_length=1, max_length=40)
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def validate_timestamp(cls, value):
        for date_format in TIMESTAMP_FORMATS:
            try:
                datetime.strptime(value, date_format)
                return value
            except ValueError:
                continue
        raise ValueError("Use YYYY-MM-DD HH:MM[:SS] or DD/MM/YYYY HH:MM[:SS].")


class SupportInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=2000)

