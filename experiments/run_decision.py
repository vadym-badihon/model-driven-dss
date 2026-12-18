from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.dataset import chronological_split, load_cluster, origins_within
from src.decision.policy import ScalingPolicy
from src.decision.simulate import quantile_coverage, simulate, tune_margin
from src.models.lgbm import LGBMForecaster

LABELS = {"cpu_usage_ghz": ("CPU", "ГГц"), "mem_usage_gb": ("RAM", "ГБ"),
          "net_total_mbs": ("Мережа", "МБ/с")}
STRATEGY_COLORS = {"Реактивна": "#9e9e9e", "LightGBM": "#257de0",
                   "LightGBM (квантиль)": "#f47230"}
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


def base_forecasts(cfg, data, split, target, lead) -> dict:
    selected = json.loads(Path(cfg["output"]["results_dir"], "selected_settings.json")
                          .read_text(encoding="utf-8"))["lightgbm"]
    lgbm_cfg = cfg["lightgbm"]
    median = LGBMForecaster(target, lead, cfg["targets"],
                            dict(lgbm_cfg["params"], objective=selected["objective"]),
                            lgbm_cfg["num_boost_round"], lgbm_cfg["early_stopping_rounds"],
                            selected["target_mode"]).fit(data, split.train, split.val)
    upper = LGBMForecaster(target, lead, cfg["targets"],
                           dict(lgbm_cfg["params"], objective="quantile",
                                alpha=cfg["decision"]["quantile"]),
                           lgbm_cfg["num_boost_round"], lgbm_cfg["early_stopping_rounds"],
                           "delta").fit(data, split.train, split.val)
    out = {}
    for part_name, part in (("val", split.val), ("test", split.test)):
        origins = origins_within(part, lead)
        out[part_name] = {
            "Реактивна": data[target].reindex(origins),
            "LightGBM": median.predict(data, origins),
            "LightGBM (квантиль)": upper.predict(data, origins),
        }
    return out


def make_policy_factory(cfg, target, scale_down_after):
    d = cfg["decision"]
    return lambda margin: ScalingPolicy(unit=d["units"][target], margin=margin,
                                        scale_down_after=scale_down_after,
                                        min_interval=d["min_interval"])


def run(cfg, data, split):
    d = cfg["decision"]
    lead = d["lead_steps"]
    lo, hi, step = d["margin_grid"]
    margins = list(np.round(np.arange(lo, hi + step / 2, step), 4))
    rows, tradeoff, capacities, coverage, curves = [], [], {}, [], []
    for target in cfg["targets"]:
        fc = base_forecasts(cfg, data, split, target, lead)
        future = data[target].shift(-lead)
        coverage.append({"target": target, "quantile": d["quantile"],
                         "coverage_val": quantile_coverage(fc["val"]["LightGBM (квантиль)"],
                                                           future.reindex(fc["val"]["Реактивна"].index)),
                         "coverage_test": quantile_coverage(fc["test"]["LightGBM (квантиль)"],
                                                            future.reindex(fc["test"]["Реактивна"].index))})
        for sda in d["tradeoff_scale_down_after"]:
            factory = make_policy_factory(cfg, target, sda)
            for strategy in STRATEGY_COLORS:
                margin, val_res = tune_margin(fc["val"][strategy], data[target], lead, factory,
                                              margins, d["target_shortage_pct"])
                test_res = simulate(fc["test"][strategy], data[target], lead, factory(margin))
                row = {"target": target, "strategy": strategy, "scale_down_after": sda,
                       "margin": margin, "val_shortage_pct": val_res["shortage_pct"],
                       "shortage_pct": test_res["shortage_pct"],
                       "overprov_pct": test_res["overprov_pct"],
                       "actions_per_day": test_res["actions_per_day"]}
                tradeoff.append(row)
                if sda == d["scale_down_after"]:
                    rows.append(row)
                    capacities[(target, strategy)] = test_res["capacity"]
        factory = make_policy_factory(cfg, target, d["scale_down_after"])
        for strategy in STRATEGY_COLORS:
            for m in margins[::2]:
                res = simulate(fc["test"][strategy], data[target], lead, factory(m))
                curves.append({"target": target, "strategy": strategy, "margin": m,
                               "shortage_pct": res["shortage_pct"],
                               "overprov_pct": res["overprov_pct"]})
        print(f"  {target:15s} готово")
    return (pd.DataFrame(rows), pd.DataFrame(tradeoff), capacities, pd.DataFrame(coverage),
            pd.DataFrame(curves))


def plot_capacity(data, capacities, target, out: Path, days: int = 2) -> None:
    name, unit = LABELS[target]
    strategies = list(STRATEGY_COLORS)
    fig, axes = plt.subplots(len(strategies), 1, figsize=(11, 7.5), sharex=True, sharey=True)
    start = capacities[(target, strategies[0])].index[0]
    window = slice(start, start + pd.Timedelta(days=days))
    actual = data[target][window]
    for ax, strategy in zip(axes, strategies):
        cap = capacities[(target, strategy)][window]
        ax.plot(actual.index, actual, color=INK, linewidth=0.9, label="Фактичне навантаження")
        ax.step(cap.index, cap, where="post", color=STRATEGY_COLORS[strategy], linewidth=1.6,
                label="Виділена потужність")
        short = actual.reindex(cap.index) > cap
        ax.scatter(cap.index[short], actual.reindex(cap.index)[short], color="#d62728", s=10,
                   zorder=3, label="Нестача")
        ax.set_title(strategy, loc="left", fontsize=10)
        ax.set_ylabel(f"{name}, {unit}")
    axes[0].legend(frameon=False, ncols=3, loc="upper right", fontsize=9)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
    fig.suptitle(f"{name}: виділена потужність за різних стратегій (тестова вибірка)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"01_capacity_{target}.png")
    plt.close(fig)


def plot_tradeoff(tradeoff: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, (target, (name, _)) in zip(axes, LABELS.items()):
        part = tradeoff[tradeoff.target == target]
        for strategy, color in STRATEGY_COLORS.items():
            s = part[part.strategy == strategy].sort_values("scale_down_after")
            ax.plot(s.actions_per_day, s.overprov_pct, marker="o", markersize=5, color=color,
                    linewidth=2, label=strategy)
        ax.set_title(name, loc="left")
        ax.set_xlabel("Дій масштабування на добу")
    axes[0].set_ylabel("Середній надлишок потужності, %")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Компроміс: частота дій проти переплати (точки — затримка зменшення 4, 2, 1 год, 30 хв)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "02_tradeoff.png")
    plt.close(fig)


def plot_curves(curves: pd.DataFrame, target_shortage: float, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, (target, (name, _)) in zip(axes, LABELS.items()):
        part = curves[curves.target == target]
        for strategy, color in STRATEGY_COLORS.items():
            s = part[part.strategy == strategy].sort_values("margin")
            ax.plot(s.shortage_pct, s.overprov_pct, color=color, linewidth=2, label=strategy)
        ax.axvline(target_shortage, color=INK2, linestyle="--", linewidth=1)
        ax.set_xlim(0, 15)
        ax.set_title(name, loc="left")
        ax.set_xlabel("Час з нестачею ресурсів, %")
    axes[0].set_ylabel("Надлишок потужності, %")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Надійність проти вартості на тесті: нижча крива — дешевша стратегія "
                 "за тієї самої надійності", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "03_reliability_vs_cost.png")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    results_dir = Path(cfg["output"]["results_dir"])
    figures_dir = Path("reports/figures/decision")
    figures_dir.mkdir(parents=True, exist_ok=True)
    style()

    data = load_cluster(Path(cfg["data"]["cluster_csv"]), cfg["data"]["timezone"])
    split = chronological_split(data.index, cfg["split"]["train_days"], cfg["split"]["val_days"])
    d = cfg["decision"]
    print(f"Рішення за прогнозом на {5 * d['lead_steps']} хв; цільова нестача ≤ {d['target_shortage_pct']}%")

    main_table, tradeoff, capacities, coverage, curves = run(cfg, data, split)
    main_table.to_csv(results_dir / "decision_test.csv", index=False)
    tradeoff.to_csv(results_dir / "decision_tradeoff.csv", index=False)
    coverage.to_csv(results_dir / "quantile_coverage.csv", index=False)
    curves.to_csv(results_dir / "decision_curves_test.csv", index=False)

    print("\nПокриття квантильного прогнозу (очікується ≈ квантиль):")
    print(coverage.round(3).to_string(index=False))
    print(f"\nТЕСТ (зменшення потужності після {5 * d['scale_down_after']} хв надлишку):")
    print(main_table.drop(columns="scale_down_after").round(2).to_string(index=False))

    for target in cfg["targets"]:
        plot_capacity(data, capacities, target, figures_dir)
    plot_tradeoff(tradeoff, figures_dir)
    plot_curves(curves, d["target_shortage_pct"], figures_dir)


if __name__ == "__main__":
    main()
