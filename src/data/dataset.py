from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class Split:
    train: pd.DatetimeIndex
    val: pd.DatetimeIndex
    test: pd.DatetimeIndex


def load_cluster(path: Path, timezone: str) -> pd.DataFrame:
    data = pd.read_csv(path, index_col=0, parse_dates=True)
    data.index = data.index.tz_localize("UTC").tz_convert(timezone).tz_localize(None)
    return data


def chronological_split(index: pd.DatetimeIndex, train_days: int, val_days: int) -> Split:
    train_end = index[0] + pd.Timedelta(days=train_days)
    val_end = train_end + pd.Timedelta(days=val_days)
    return Split(
        train=index[index < train_end],
        val=index[(index >= train_end) & (index < val_end)],
        test=index[index >= val_end],
    )


def origins_within(part: pd.DatetimeIndex, horizon: int, freq: str = "5min") -> pd.DatetimeIndex:
    last_allowed = part[-1] - horizon * pd.Timedelta(freq)
    return part[part <= last_allowed]
