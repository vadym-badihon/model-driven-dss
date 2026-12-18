from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Recommendation:
    action: str
    units: int
    capacity_units: int
    required_units: int
    forecast: float
    explanation: str


@dataclass
class ScalingPolicy:
    unit: float
    margin: float = 0.1
    scale_down_after: int = 12
    min_interval: int = 6
    capacity_units: int | None = None
    _since_action: int = 10**9
    _recent_required: deque = field(default_factory=deque)

    def required(self, forecast: float) -> int:
        return max(1, math.ceil(forecast * (1 + self.margin) / self.unit))

    def step(self, forecast: float, unit_name: str = "") -> Recommendation:
        need = self.required(forecast)
        self._since_action += 1
        self._recent_required.append(need)
        if len(self._recent_required) > self.scale_down_after:
            self._recent_required.popleft()

        current = self.capacity_units
        if current is None:
            self.capacity_units = need
            return Recommendation("залишити", 0, need, need, forecast,
                                  f"стартова потужність {need} од.")
        if need > current:
            self._apply(need)
            return Recommendation("додати", need - current, need, need, forecast,
                                  f"прогноз {forecast:.0f}{unit_name} із запасом {self.margin:.0%} "
                                  f"потребує {need} од., зараз {current}")
        surplus_long = (len(self._recent_required) == self.scale_down_after
                        and max(self._recent_required) < current)
        if surplus_long and self._since_action >= self.min_interval:
            target = max(self._recent_required)
            self._apply(target)
            return Recommendation("прибрати", current - target, target, need, forecast,
                                  f"протягом {self.scale_down_after} кроків поспіль потрібно "
                                  f"не більше {target} од. із {current}")
        return Recommendation("залишити", 0, current, need, forecast,
                              f"прогноз {forecast:.0f}{unit_name} вміщується в {current} од.")

    def restore(self, capacity_units: int, recent_forecasts: list[float], steps_since_action: int) -> None:
        self.capacity_units = capacity_units
        keep = recent_forecasts[len(recent_forecasts) - (self.scale_down_after - 1):]
        self._recent_required = deque(self.required(f) for f in keep)
        self._since_action = steps_since_action - 1

    def _apply(self, units: int) -> None:
        self.capacity_units = units
        self._since_action = 0
