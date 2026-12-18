from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Target = Literal["cpu_usage_ghz", "mem_usage_gb", "net_total_mbs"]
NonNegative = Field(ge=0, allow_inf_nan=False)


class Point(BaseModel):
    timestamp: datetime = Field(description="Час точки; без часового поясу вважається локальним "
                                            "часом дата-центру (Europe/Amsterdam)")
    cpu_usage_ghz: float = NonNegative
    mem_usage_gb: float = NonNegative
    net_total_mbs: float = NonNegative
    reporting_vms: int | None = Field(default=None, ge=0,
                                      description="Скільки VM звітувало; потрібно для виправлення збоїв моніторингу")


class HistoryRequest(BaseModel):
    target: Target
    history: list[Point] = Field(min_length=1, max_length=4032,
                                 description="Щонайменше 300 точок (25 год) підряд із кроком 5 хв")


class ForecastRequest(HistoryRequest):
    horizons: list[int] = Field(default=[5, 30, 60], min_length=1, description="Горизонти, хв")


class RecommendRequest(HistoryRequest):
    current_units: int | None = Field(default=None, ge=1,
                                      description="Скільки одиниць ресурсу виділено зараз; "
                                                  "без значення — розрахунок стартової потужності")
    minutes_since_last_action: int | None = Field(default=None, ge=0,
                                                  description="Скільки хвилин минуло від останньої зміни потужності")


class ForecastPoint(BaseModel):
    horizon_min: int
    timestamp: datetime
    value: float = Field(description="Прогноз")
    upper: float = Field(description="Верхня оцінка (квантиль 0.9)")


class ForecastResponse(BaseModel):
    target: Target
    unit: str
    origin: datetime = Field(description="Останній момент історії, від якого зроблено прогноз")
    repaired_points: list[datetime]
    forecasts: list[ForecastPoint]


class RecommendResponse(BaseModel):
    target: Target
    unit: str
    origin: datetime
    for_time: datetime = Field(description="Момент, на який розраховано потужність (origin + 30 хв)")
    action: Literal["додати", "прибрати", "залишити"]
    units: int = Field(description="На скільки одиниць змінити")
    capacity_units: int = Field(description="Кількість одиниць після виконання рекомендації")
    required_units: int
    unit_size: float = Field(description="Розмір однієї одиниці ресурсу")
    forecast_upper: float = Field(description="Верхня оцінка прогнозу, на якій базується рішення")
    margin: float = Field(description="Запас понад прогноз, підібраний на валідації")
    explanation: str
    repaired_points: list[datetime]


class ModelInfo(BaseModel):
    target: Target
    unit: str
    model: str
    horizons_min: list[int]
    quantile: float
    margin: float
    unit_size: float


class ModelsResponse(BaseModel):
    trained_at: str
    train_period: list[str]
    val_period: list[str]
    min_history_points: int
    models: list[ModelInfo]


class HealthResponse(BaseModel):
    status: Literal["ok", "models_not_loaded"]
