from __future__ import annotations

import numpy as np


def mae(y, y_hat) -> float:
    return float(np.mean(np.abs(y - y_hat)))


def rmse(y, y_hat) -> float:
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def mape(y, y_hat) -> float:
    return float(100 * np.mean(np.abs((y - y_hat) / y)))


def mase(y, y_hat, scale: float) -> float:
    return mae(y, y_hat) / scale


def r2(y, y_hat) -> float:
    return float(1 - np.sum((y - y_hat) ** 2) / np.sum((y - np.mean(y)) ** 2))


def naive_scale(train_series) -> float:
    return float(np.mean(np.abs(np.diff(np.asarray(train_series)))))


def all_metrics(y, y_hat, scale: float) -> dict:
    y, y_hat = np.asarray(y, dtype=float), np.asarray(y_hat, dtype=float)
    return {
        "MAE": mae(y, y_hat),
        "RMSE": rmse(y, y_hat),
        "MAPE": mape(y, y_hat),
        "MASE": mase(y, y_hat, scale),
        "R2": r2(y, y_hat),
    }
