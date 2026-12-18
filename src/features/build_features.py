from __future__ import annotations

import numpy as np
import pandas as pd

STEPS_PER_DAY = 288
LAGS = [0, 1, 2, 3, 6, 12, 24, 48, STEPS_PER_DAY]
ROLL_WINDOWS = [6, 12, 72]


def series_features(data: pd.DataFrame, signals: list[str]) -> pd.DataFrame:
    feats = {}
    for s in signals:
        x = data[s]
        for k in LAGS:
            feats[f"{s}_lag{k}"] = x.shift(k)
        feats[f"{s}_diff1"] = x - x.shift(1)
        feats[f"{s}_diff6"] = x - x.shift(6)
        for w in ROLL_WINDOWS:
            r = x.rolling(w)
            feats[f"{s}_mean{w}"] = r.mean()
            feats[f"{s}_std{w}"] = r.std()
            feats[f"{s}_min{w}"] = r.min()
            feats[f"{s}_max{w}"] = r.max()
    return pd.DataFrame(feats, index=data.index)


def horizon_features(data: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
    target_time = data.index + horizon * pd.Timedelta("5min")
    minutes = target_time.hour * 60 + target_time.minute
    return pd.DataFrame({
        "tgt_hour": target_time.hour,
        "tgt_day_of_week": target_time.day_of_week,
        "tgt_weekend": (target_time.day_of_week >= 5).astype(int),
        "tgt_tod_sin": np.sin(2 * np.pi * minutes / 1440),
        "tgt_tod_cos": np.cos(2 * np.pi * minutes / 1440),
        f"{target}_same_time_yesterday": data[target].shift(STEPS_PER_DAY - horizon),
    }, index=data.index)


def make_features(data: pd.DataFrame, signals: list[str], target: str, horizon: int) -> pd.DataFrame:
    return pd.concat([series_features(data, signals), horizon_features(data, target, horizon)], axis=1)
