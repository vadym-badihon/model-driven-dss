from __future__ import annotations

import pandas as pd


def bias_pct(actual: pd.Series, pred: pd.Series) -> float:
    return float(100 * (pred.mean() - actual.mean()) / actual.mean())


def peak_stats(actual: pd.Series, pred: pd.Series, threshold: float) -> dict:
    high, pred_high = actual > threshold, pred > threshold
    caught = int((high & pred_high).sum())
    return {
        "peaks": int(high.sum()),
        "caught": caught,
        "phantom": int((~high & pred_high).sum()),
        "recall": caught / high.sum() if high.sum() else float("nan"),
        "precision": caught / pred_high.sum() if pred_high.sum() else float("nan"),
    }


def daily_wins(actual: pd.Series, pred: pd.Series, naive: pd.Series) -> tuple[int, int]:
    err = pd.DataFrame({"model": (actual - pred).abs(), "naive": (actual - naive).abs()})
    day = (err.index - err.index[0]) // pd.Timedelta(days=1)
    by_day = err.groupby(day).mean()
    return int((by_day.model < by_day.naive).sum()), len(by_day)


def events_per_split(series: pd.Series, split, threshold: float) -> dict:
    return {name: int((series.loc[idx] > threshold).sum())
            for name, idx in (("train", split.train), ("val", split.val), ("test", split.test))}


def warnings_for(row: dict, naive_row: dict) -> list[str]:
    out = []
    if abs(row["bias_pct"]) > 10:
        side = "занижує" if row["bias_pct"] < 0 else "завищує"
        out.append(f"{side} в середньому на {abs(row['bias_pct']):.0f}%")
    if row["peaks"] > 0 and row["recall"] < naive_row["recall"]:
        out.append(f"ловить піки гірше за наївний ({row['caught']} проти {naive_row['caught']} з {row['peaks']})")
    if row["days_won"] < row["days_total"]:
        out.append(f"краща за наївний лише в {row['days_won']} з {row['days_total']} днів")
    return out


def diagnose(cfg, data, split, predictions) -> pd.DataFrame:
    rows = []
    for target in cfg["targets"]:
        threshold = data.loc[split.train, target].quantile(0.9)
        for h in cfg["horizons"]["main"]:
            naive = predictions[(target, h, "Наївний")]
            actual = data[target].shift(-h).reindex(naive.index)
            for (t, hh, model), pred in predictions.items():
                if (t, hh) != (target, h):
                    continue
                won, total = daily_wins(actual, pred, naive)
                rows.append({"target": target, "horizon": h, "minutes": 5 * h, "model": model,
                             "threshold": threshold, "bias_pct": bias_pct(actual, pred),
                             **peak_stats(actual, pred, threshold),
                             "days_won": won, "days_total": total})
    return pd.DataFrame(rows)


def print_diagnostics(cfg, data, split, diag: pd.DataFrame) -> None:
    print("\nДІАГНОСТИКА")
    for target in cfg["targets"]:
        threshold = data.loc[split.train, target].quantile(0.9)
        ev = events_per_split(data[target], split, threshold)
        print(f"{target}: поріг P90 = {threshold:.0f}; перевищень — train {ev['train']}, "
              f"val {ev['val']}, test {ev['test']}")
        if ev["test"] == 0:
            print("  ⚠ на тесті немає жодного перевищення порогу: рекомендації для цього ряду не перевірити")
    baselines = ("Наївний", "Сезонний наївний")
    for _, row in diag[~diag.model.isin(baselines)].iterrows():
        naive_row = diag[(diag.target == row.target) & (diag.horizon == row.horizon)
                         & (diag.model == "Наївний")].iloc[0]
        for w in warnings_for(row, naive_row):
            print(f"  ⚠ {row.model}, {row.target}, {row.minutes} хв: {w}")
