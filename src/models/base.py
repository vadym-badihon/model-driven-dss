from __future__ import annotations

import pandas as pd


class Forecaster:
    name = "base"

    def __init__(self, target: str, horizon: int):
        self.target = target
        self.horizon = horizon

    def fit(self, data: pd.DataFrame, train: pd.DatetimeIndex, val: pd.DatetimeIndex) -> "Forecaster":
        return self

    def predict(self, data: pd.DataFrame, origins: pd.DatetimeIndex) -> pd.Series:
        raise NotImplementedError
