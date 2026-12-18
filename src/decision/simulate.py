from __future__ import annotations

import numpy as np
import pandas as pd

from src.decision.policy import ScalingPolicy


def simulate(forecast: pd.Series, actual: pd.Series, lead: int, policy: ScalingPolicy) -> dict:
    step = pd.Timedelta("5min")
    capacity = {}
    actions = 0
    for t, value in forecast.items():
        rec = policy.step(float(value))
        capacity[t + lead * step] = rec.capacity_units * policy.unit
        actions += rec.action != "залишити"
    capacity = pd.Series(capacity)
    fact = actual.reindex(capacity.index)
    ok = fact.notna()
    capacity, fact = capacity[ok], fact[ok]
    days = len(fact) * 5 / 1440
    return {
        "shortage_pct": float(100 * (fact > capacity).mean()),
        "overprov_pct": float(100 * (capacity.sum() / fact.sum() - 1)),
        "actions_per_day": actions / days,
        "capacity": capacity,
    }


def tune_margin(forecast, actual, lead, make_policy, margins, target_shortage_pct) -> tuple[float, dict]:
    for m in margins:
        res = simulate(forecast, actual, lead, make_policy(m))
        if res["shortage_pct"] <= target_shortage_pct:
            return m, res
    return margins[-1], res


def quantile_coverage(forecast: pd.Series, actual_future: pd.Series) -> float:
    ok = actual_future.notna() & forecast.notna()
    return float(np.mean(actual_future[ok] <= forecast[ok]))
