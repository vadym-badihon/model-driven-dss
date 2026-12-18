from __future__ import annotations

import pandas as pd

from src.models.base import Forecaster

STEPS_PER_DAY = 288


class NaiveForecaster(Forecaster):
    name = "Наївний"

    def predict(self, data, origins):
        return data[self.target].reindex(origins)


class SeasonalNaiveForecaster(Forecaster):
    name = "Сезонний наївний"

    def predict(self, data, origins):
        return data[self.target].shift(STEPS_PER_DAY - self.horizon).reindex(origins)
