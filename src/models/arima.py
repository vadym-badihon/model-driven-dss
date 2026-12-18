from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.base import Forecaster

MINUTES_PER_DAY = 1440


def fourier_terms(index: pd.DatetimeIndex, n_harmonics: int) -> pd.DataFrame | None:
    if n_harmonics == 0:
        return None
    minutes = index.hour * 60 + index.minute
    cols = {}
    for k in range(1, n_harmonics + 1):
        angle = 2 * np.pi * k * minutes / MINUTES_PER_DAY
        cols[f"sin{k}"] = np.sin(angle)
        cols[f"cos{k}"] = np.cos(angle)
    return pd.DataFrame(cols, index=index)


def _rows(exog, idx):
    return None if exog is None else exog.loc[idx].to_numpy()


class ArimaForecaster(Forecaster):
    name = "ARIMA"
    _cache: dict = {}

    def __init__(self, target, horizon, order=(1, 0, 1), n_harmonics=3, max_horizon=72):
        super().__init__(target, horizon)
        self.order = tuple(order)
        self.n_harmonics = n_harmonics
        self.max_horizon = max_horizon
        self.result = None
        self.train_end = None

    def _key(self, first_origin):
        return (self.target, self.order, self.n_harmonics, self.train_end, first_origin)

    def fit(self, data, train, val):
        self.train_end = train[-1]
        key = (self.target, self.order, self.n_harmonics, self.train_end)
        if key in ArimaForecaster._cache:
            self.result = ArimaForecaster._cache[key]
            return self
        y = data.loc[train, self.target]
        trend = "c" if self.order[1] == 0 else "n"
        model = SARIMAX(y.to_numpy(), exog=_rows(fourier_terms(train, self.n_harmonics), train),
                        order=self.order, trend=trend)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.result = model.fit(disp=False, maxiter=200)
        ArimaForecaster._cache[key] = self.result
        return self

    def aic(self) -> float:
        return float(self.result.aic)

    def _rolling_forecasts(self, data, first_origin) -> pd.DataFrame:
        key = self._key(first_origin)
        if key in ArimaForecaster._cache:
            return ArimaForecaster._cache[key]
        index = data.index
        y = data[self.target]
        exog = fourier_terms(index, self.n_harmonics)
        res = self.result
        gap = index[(index > self.train_end) & (index <= first_origin)]
        if len(gap):
            res = res.extend(y.loc[gap].to_numpy(), exog=_rows(exog, gap))
        origins = index[index >= first_origin]
        out = np.full((len(origins), self.max_horizon), np.nan)
        pos = index.get_loc(first_origin)
        for i, t in enumerate(origins):
            future = index[pos + i + 1: pos + i + 1 + self.max_horizon]
            if len(future):
                fc = res.forecast(steps=len(future), exog=_rows(exog, future))
                out[i, :len(future)] = fc
            if pos + i + 1 < len(index):
                nxt = index[pos + i + 1]
                res = res.extend(y.loc[[nxt]].to_numpy(), exog=_rows(exog, [nxt]))
        frame = pd.DataFrame(out, index=origins, columns=range(1, self.max_horizon + 1))
        ArimaForecaster._cache[key] = frame
        return frame

    def predict(self, data, origins):
        frame = self._rolling_forecasts(data, origins[0])
        return frame.loc[origins, self.horizon]
