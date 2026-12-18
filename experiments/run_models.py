from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config
from src.data.dataset import chronological_split, load_cluster, origins_within
from src.evaluation.diagnostics import diagnose, print_diagnostics
from src.evaluation.metrics import all_metrics, naive_scale
from src.models.lgbm import LGBMForecaster
from src.models.naive import NaiveForecaster, SeasonalNaiveForecaster
from src.models.arima import ArimaForecaster
from src.models.gru import GRUForecaster

TARGET_LABELS = {"cpu_usage_ghz": "CPU, ГГц", "mem_usage_gb": "RAM, ГБ", "net_total_mbs": "Мережа, МБ/с"}
MODEL_COLORS = {"Наївний": "#9e9e9e", "Сезонний наївний": "#f47230", "LightGBM": "#257de0",
                "ARIMA": "#00b894", "GRU": "#8e5bd8"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def make_models(cfg: dict, target: str, horizon: int, chosen: dict) -> list:
    lgbm_cfg, lgbm_best, arima_best = cfg["lightgbm"], chosen["lightgbm"], chosen["arima"][target]
    return [
        NaiveForecaster(target, horizon),
        SeasonalNaiveForecaster(target, horizon),
        LGBMForecaster(target, horizon, signals=cfg["targets"],
                       params=dict(lgbm_cfg["params"], objective=lgbm_best["objective"]),
                       num_boost_round=lgbm_cfg["num_boost_round"],
                       early_stopping_rounds=lgbm_cfg["early_stopping_rounds"],
                       target_mode=lgbm_best["target_mode"]),
        ArimaForecaster(target, horizon, order=arima_best["order"],
                         n_harmonics=arima_best["n_harmonics"],
                         max_horizon=max(cfg["horizons"]["curve"])),
        make_gru(cfg, target, horizon, **chosen["gru"][target]),
    ]


def make_gru(cfg, target, horizon, window, hidden_size):
    p = cfg["gru"]["params"]
    return GRUForecaster(target, horizon, cfg["targets"], window=window, hidden_size=hidden_size,
                          max_horizon=max(cfg["horizons"]["curve"]), lr=p["lr"],
                          batch_size=p["batch_size"], max_epochs=p["max_epochs"],
                          patience=p["patience"], seed=p["seed"])


def select_lgbm_settings(cfg, data, split) -> pd.DataFrame:
    rows = []
    for target in cfg["targets"]:
        scale = naive_scale(data.loc[split.train, target])
        for h in cfg["horizons"]["main"]:
            origins = origins_within(split.val, h)
            actual = data[target].shift(-h).reindex(origins)
            naive = NaiveForecaster(target, h).predict(data, origins)
            rows.append({"target": target, "horizon": h, "setting": "Наївний",
                         **all_metrics(actual, naive, scale)})
            for mode in cfg["lightgbm"]["candidates"]["target_modes"]:
                for objective in cfg["lightgbm"]["candidates"]["objectives"]:
                    params = dict(cfg["lightgbm"]["params"], objective=objective)
                    m = LGBMForecaster(target, h, cfg["targets"], params,
                                       cfg["lightgbm"]["num_boost_round"],
                                       cfg["lightgbm"]["early_stopping_rounds"], mode)
                    pred = m.fit(data, split.train, split.val).predict(data, origins)
                    rows.append({"target": target, "horizon": h, "setting": f"{mode} / {objective}",
                                 **all_metrics(actual, pred, scale)})
    return pd.DataFrame(rows)


def select_arima_settings(cfg, data, split) -> pd.DataFrame:
    cand = cfg["arima"]["candidates"]
    rows = []
    for target in cfg["targets"]:
        scale = naive_scale(data.loc[split.train, target])
        for order in cand["orders"]:
            for k in cand["n_harmonics"]:
                fitted = None
                for h in cfg["horizons"]["main"]:
                    origins = origins_within(split.val, h)
                    actual = data[target].shift(-h).reindex(origins)
                    m = ArimaForecaster(target, h, order, k, max(cfg["horizons"]["main"]))
                    m.fit(data, split.train, split.val)
                    fitted = m
                    pred = m.predict(data, origins)
                    rows.append({"target": target, "horizon": h, "order": str(tuple(order)),
                                 "n_harmonics": k, "AIC": fitted.aic(),
                                 **all_metrics(actual, pred, scale)})
                print(f"  {target:15s} ARIMA{tuple(order)} K={k} готово")
    return pd.DataFrame(rows)


def select_gru_settings(cfg, data, split) -> pd.DataFrame:
    cand = cfg["gru"]["candidates"]
    rows = []
    for target in cfg["targets"]:
        scale = naive_scale(data.loc[split.train, target])
        for window in cand["window"]:
            for hidden in cand["hidden_size"]:
                m = make_gru(cfg, target, 1, window, hidden).fit(data, split.train, split.val)
                for h in cfg["horizons"]["main"]:
                    m.horizon = h
                    origins = origins_within(split.val, h)
                    actual = data[target].shift(-h).reindex(origins)
                    rows.append({"target": target, "horizon": h, "window": window,
                                 "hidden_size": hidden, "epochs": m.state["epochs"],
                                 **all_metrics(actual, m.predict(data, origins), scale)})
                print(f"  {target:15s} GRU window={window} hidden={hidden} готово")
    return pd.DataFrame(rows)


def choose_gru(settings: pd.DataFrame) -> dict:
    chosen = {}
    for target, part in settings.groupby("target"):
        window, hidden = part.groupby(["window", "hidden_size"]).MAE.mean().idxmin()
        chosen[target] = {"window": int(window), "hidden_size": int(hidden)}
    return chosen


def choose_lgbm(settings: pd.DataFrame) -> dict:
    best = settings[settings.setting != "Наївний"].groupby("setting").MASE.mean().idxmin()
    mode, objective = best.split(" / ")
    return {"target_mode": mode, "objective": objective}


def choose_arima(settings: pd.DataFrame) -> dict:
    chosen = {}
    for target, part in settings.groupby("target"):
        order, k = part.groupby(["order", "n_harmonics"]).MAE.mean().idxmin()
        chosen[target] = {"order": list(ast.literal_eval(order)), "n_harmonics": int(k)}
    return chosen


def run(cfg, data, split, chosen):
    metrics, predictions, importances = [], {}, {}
    for target in cfg["targets"]:
        scale = naive_scale(data.loc[split.train, target])
        for h in cfg["horizons"]["curve"]:
            origins = origins_within(split.test, h)
            actual = data[target].shift(-h).reindex(origins)
            for model in make_models(cfg, target, h, chosen):
                t0 = time.perf_counter()
                model.fit(data, split.train, split.val)
                fit_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                pred = model.predict(data, origins)
                pred_ms = 1000 * (time.perf_counter() - t0) / len(origins)
                metrics.append({"target": target, "horizon": h, "minutes": 5 * h, "model": model.name,
                                **all_metrics(actual, pred, scale),
                                "fit_s": fit_s, "predict_ms_per_point": pred_ms})
                if h in cfg["horizons"]["main"]:
                    predictions[(target, h, model.name)] = pred
                if isinstance(model, LGBMForecaster):
                    importances[(target, h)] = model.feature_importance()
            print(f"  {target:15s} h={h:3d} готово")
    return pd.DataFrame(metrics), predictions, importances


def plot_error_vs_horizon(metrics: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (target, label) in zip(axes, TARGET_LABELS.items()):
        part = metrics[metrics.target == target]
        for model, color in MODEL_COLORS.items():
            m = part[part.model == model].sort_values("minutes")
            ax.plot(m.minutes, m.MAE, marker="o", markersize=4, color=color, linewidth=2, label=model)
        ax.set_title(label, loc="left")
        ax.set_xlabel("Горизонт прогнозу, хв")
        ax.set_xticks([5, 60, 120, 180, 240, 300, 360])
    axes[0].set_ylabel("MAE на тесті")
    axes[0].legend(frameon=False)
    fig.suptitle("Похибка прогнозу залежно від горизонту", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "01_mae_vs_horizon.png")
    plt.close(fig)


def plot_forecast(data, predictions, target, h, out: Path, days: int = 2) -> None:
    key_naive, key_lgbm = (target, h, "Наївний"), (target, h, "LightGBM")
    naive, lgbm = predictions[key_naive], predictions[key_lgbm]
    shift = h * pd.Timedelta("5min")
    start = naive.index[0]
    window = slice(start, start + pd.Timedelta(days=days))
    actual = data[target][window]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(actual.index, actual, color=INK, linewidth=1.2, label="Факт")
    ax.plot(naive.index + shift, naive, color=MODEL_COLORS["Наївний"], linewidth=1, label="Наївний")
    ax.plot(lgbm.index + shift, lgbm, color=MODEL_COLORS["LightGBM"], linewidth=1, label="LightGBM")
    arima = predictions[(target, h, "ARIMA")]
    ax.plot(arima.index + shift, arima, color=MODEL_COLORS["ARIMA"], linewidth=1, label="ARIMA")
    gru = predictions[(target, h, "GRU")]
    ax.plot(gru.index + shift, gru, color=MODEL_COLORS["GRU"], linewidth=1, label="GRU")
    ax.set_xlim(actual.index[0], actual.index[-1])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
    ax.set_ylabel(TARGET_LABELS[target])
    ax.legend(frameon=False, ncols=5, loc="upper left")
    ax.set_title(f"Прогноз на {5 * h} хв уперед проти фактичних значень (тестова вибірка)", loc="left")
    fig.savefig(out / f"02_forecast_{target}_h{h}.png")
    plt.close(fig)


def plot_importance(importances, target, h, out: Path, top: int = 15) -> None:
    imp = importances[(target, h)]
    imp = (imp / imp.sum() * 100).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index, imp.values, color=MODEL_COLORS["LightGBM"], height=0.6)
    ax.set_xlabel("Частка сумарного приросту якості (gain), %")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Найважливіші ознаки LightGBM: {TARGET_LABELS[target]}, горизонт {5 * h} хв", loc="left")
    fig.savefig(out / f"03_importance_{target}_h{h}.png")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    results_dir, figures_dir = Path(cfg["output"]["results_dir"]), Path(cfg["output"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    style()

    data = load_cluster(Path(cfg["data"]["cluster_csv"]), cfg["data"]["timezone"])
    split = chronological_split(data.index, cfg["split"]["train_days"], cfg["split"]["val_days"])
    print(f"train: {split.train[0]} — {split.train[-1]} ({len(split.train)} точок)")
    print(f"val:   {split.val[0]} — {split.val[-1]} ({len(split.val)} точок)")
    print(f"test:  {split.test[0]} — {split.test[-1]} ({len(split.test)} точок)")

    print("Вибір налаштувань LightGBM на валідації...")
    settings = select_lgbm_settings(cfg, data, split)
    settings.to_csv(results_dir / "lgbm_settings_val.csv", index=False)
    print(settings.pivot_table(index=["target", "horizon"], columns="setting", values="MAE").round(1))

    print("Вибір налаштувань ARIMA на валідації...")
    arima_settings = select_arima_settings(cfg, data, split)
    arima_settings.to_csv(results_dir / "arima_settings_val.csv", index=False)
    print(arima_settings.pivot_table(index=["target", "order", "n_harmonics"], columns="horizon",
                                      values="MAE").round(1))

    print("Вибір налаштувань GRU на валідації...")
    gru_settings = select_gru_settings(cfg, data, split)
    gru_settings.to_csv(results_dir / "gru_settings_val.csv", index=False)
    print(gru_settings.pivot_table(index=["target", "window", "hidden_size"], columns="horizon",
                                    values="MAE").round(1))

    chosen = {"lightgbm": choose_lgbm(settings), "arima": choose_arima(arima_settings),
              "gru": choose_gru(gru_settings)}
    (results_dir / "selected_settings.json").write_text(
        json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Обрано на валідації:", json.dumps(chosen, ensure_ascii=False))

    print("Основний експеримент на тесті...")
    metrics, predictions, importances = run(cfg, data, split, chosen)
    metrics.to_csv(results_dir / "metrics_test_all.csv", index=False)
    main_table = metrics[metrics.horizon.isin(cfg["horizons"]["main"])]
    main_table.to_csv(results_dir / "metrics_test_main.csv", index=False)
    print(main_table.pivot_table(index=["target", "minutes"], columns="model", values="MAE").round(2))

    diag = diagnose(cfg, data, split, predictions)
    diag.to_csv(results_dir / "diagnostics_test.csv", index=False)
    print_diagnostics(cfg, data, split, diag)

    plot_error_vs_horizon(metrics, figures_dir)
    for target in cfg["targets"]:
        plot_forecast(data, predictions, target, 6, figures_dir)
    plot_importance(importances, "cpu_usage_ghz", 6, figures_dir)


if __name__ == "__main__":
    main()
