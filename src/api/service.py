from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.load_bitbrains import repair_monitoring_gaps
from src.decision.policy import Recommendation, ScalingPolicy
from src.features.build_features import STEPS_PER_DAY

STEP = pd.Timedelta("5min")
UNITS = {"cpu_usage_ghz": "ГГц", "mem_usage_gb": "ГБ", "net_total_mbs": "МБ/с"}


class InvalidRequest(ValueError):
    pass


@dataclass
class History:
    data: pd.DataFrame
    repaired: list[pd.Timestamp]


class ForecastService:
    def __init__(self, bundle: dict):
        self.models = bundle["models"]
        self.meta = bundle["meta"]
        self.decision = self.meta["decision"]

    @classmethod
    def load(cls, path: Path) -> "ForecastService":
        with open(path, "rb") as f:
            return cls(pickle.load(f))

    @property
    def min_points(self) -> int:
        return STEPS_PER_DAY + self.decision["scale_down_after"]

    def prepare(self, points: list[dict]) -> History:
        if len(points) < self.min_points:
            raise InvalidRequest(f"потрібно щонайменше {self.min_points} точок історії "
                                 f"(25 год з кроком 5 хв), отримано {len(points)}")
        data = pd.DataFrame(points)
        data.index = pd.DatetimeIndex([self._local_time(t) for t in data.pop("timestamp")])
        steps = data.index.to_series().diff().iloc[1:]
        bad = steps[steps != STEP]
        if len(bad):
            raise InvalidRequest(f"точки мають іти підряд із кроком 5 хв; порушення перед "
                                 f"{bad.index[0]} (крок {bad.iloc[0].total_seconds() / 60:g} хв)")

        repaired = []
        if "reporting_vms" in data and data["reporting_vms"].notna().any():
            if data["reporting_vms"].isna().any():
                raise InvalidRequest("reporting_vms має бути або в усіх точках, або в жодній")
            gaps = repair_monitoring_gaps(data)
            data = data.ffill().bfill()
            repaired = list(data.index[gaps])
        return History(data.drop(columns="reporting_vms", errors="ignore"), repaired)

    def forecast(self, history: History, target: str, horizons_min: list[int]) -> list[dict]:
        origin = history.data.index[[-1]]
        out = []
        for minutes in horizons_min:
            h = self._horizon(minutes)
            pair = self.models[target][h]
            out.append({
                "horizon_min": minutes,
                "timestamp": origin[0] + h * STEP,
                "value": float(pair["median"].predict(history.data, origin).iloc[0]),
                "upper": float(pair["upper"].predict(history.data, origin).iloc[0]),
            })
        return out

    def recommend(self, history: History, target: str, current_units: int | None,
                  minutes_since_last_action: int | None) -> tuple[Recommendation, float]:
        d = self.decision
        upper = self.models[target][d["lead_steps"]]["upper"]
        origins = history.data.index[-d["scale_down_after"]:]
        forecasts = upper.predict(history.data, origins).to_numpy()
        margin = d["margins"][target]
        policy = ScalingPolicy(unit=d["units"][target], margin=margin,
                               scale_down_after=d["scale_down_after"], min_interval=d["min_interval"])
        if current_units is not None:
            steps = 10**9 if minutes_since_last_action is None else minutes_since_last_action // 5
            policy.restore(current_units, list(forecasts[:-1]), steps)
        rec = policy.step(float(forecasts[-1]), unit_name=f" {UNITS[target]}")
        return rec, margin

    def _horizon(self, minutes: int) -> int:
        allowed = [5 * h for h in self.meta["horizons"]]
        if minutes not in allowed:
            raise InvalidRequest(f"горизонт {minutes} хв не підтримується; доступні: {allowed}")
        return minutes // 5

    def _local_time(self, t) -> pd.Timestamp:
        t = pd.Timestamp(t)
        return t.tz_convert(self.meta["timezone"]).tz_localize(None) if t.tzinfo else t
