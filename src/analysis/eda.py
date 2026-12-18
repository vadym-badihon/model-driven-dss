from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
STEPS_PER_DAY = 288
STEPS_PER_WEEK = 7 * STEPS_PER_DAY
LOCAL_TZ = "Europe/Amsterdam"
WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"]

METRICS = {
    "cpu_usage_ghz": ("CPU, ГГц", BLUE),
    "mem_usage_gb": ("RAM, ГБ", ORANGE),
    "net_total_mbs": ("Мережа, МБ/с", AQUA),
}


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "lines.linewidth": 1.2,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def date_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def plot_overview(c: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, (col, (label, color)) in zip(axes, METRICS.items()):
        ax.plot(c.index, c[col], color=color, linewidth=0.6)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Дата (2013 р.)")
    date_axis(axes[-1])
    fig.suptitle("Сумарне навантаження кластера fastStorage, крок 5 хв", x=0.01, ha="left")
    save(fig, out, "01_overview")


def plot_daily_profile(c: pd.DataFrame, out: Path) -> None:
    df = c[["cpu_usage_ghz"]].copy()
    df["hour"] = df.index.hour + df.index.minute / 60
    df["weekend"] = df.index.day_of_week >= 5
    fig, ax = plt.subplots(figsize=(8, 4))
    for is_weekend, color, label in [(False, BLUE, "Будні"), (True, ORANGE, "Вихідні")]:
        g = df[df.weekend == is_weekend].groupby("hour")["cpu_usage_ghz"]
        m, q1, q3 = g.mean(), g.quantile(0.25), g.quantile(0.75)
        ax.plot(m.index, m, color=color, linewidth=2, label=label)
        ax.fill_between(m.index, q1, q3, color=color, alpha=0.15, linewidth=0)
        ax.annotate(label, (m.index[-1], m.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Година доби")
    ax.set_ylabel("CPU, ГГц")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Добовий профіль CPU (лінія — середнє, смуга — 25–75 перцентилі)", loc="left")
    save(fig, out, "02_daily_profile")


def plot_week_heatmap(c: pd.DataFrame, out: Path) -> None:
    pivot = (c["cpu_usage_ghz"].groupby([c.index.day_of_week, c.index.hour]).mean()
             .unstack())
    fig, ax = plt.subplots(figsize=(10, 3.4))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Blues")
    ax.set_yticks(range(7), WEEKDAYS)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Година доби")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("CPU, ГГц")
    ax.set_title("Середнє навантаження CPU за днями тижня та годинами", loc="left")
    save(fig, out, "03_week_heatmap")


def plot_acf(c: pd.DataFrame, out: Path) -> dict:
    nlags = 8 * STEPS_PER_DAY
    values = acf(c["cpu_usage_ghz"], nlags=nlags, fft=True)
    lags_days = np.arange(nlags + 1) / STEPS_PER_DAY
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(lags_days, values, color=BLUE)
    ax.axhline(0, color=INK2, linewidth=0.8)
    for d in (1, 7):
        ax.axvline(d, color=ORANGE, linewidth=1, linestyle="--")
        ax.annotate(f"{d} доб.", (d, values[d * STEPS_PER_DAY]), xytext=(4, 6),
                    textcoords="offset points", color=INK)
    ax.set_xlabel("Лаг, доби")
    ax.set_ylabel("ACF")
    ax.set_title("Автокореляційна функція сумарного CPU", loc="left")
    save(fig, out, "04_acf_cpu")
    return {"acf_lag_1step": float(values[1]),
            "acf_lag_1day": float(values[STEPS_PER_DAY]),
            "acf_lag_7days": float(values[STEPS_PER_WEEK])}

def plot_stl(c: pd.DataFrame, out: Path) -> dict:
    hourly = c["cpu_usage_ghz"].resample("1h").mean()
    res = STL(hourly, period=24, seasonal=169, robust=True).fit()
    parts = [("Ряд", hourly), ("Тренд", res.trend),
             ("Добова сезонність", res.seasonal), ("Залишок", res.resid)]
    fig, axes = plt.subplots(4, 1, figsize=(10, 7.5), sharex=True)
    for ax, (name, s) in zip(axes, parts):
        ax.plot(s.index, s, color=BLUE if name != "Залишок" else INK2, linewidth=0.8)
        ax.set_ylabel(name, fontsize=9)
    axes[-1].set_xlabel("Дата (2013 р.)")
    date_axis(axes[-1])
    fig.suptitle("STL-декомпозиція сумарного CPU (ГГц, погодинні середні)", x=0.01, ha="left")
    save(fig, out, "05_stl_cpu")
    var = np.var(hourly - res.trend)
    return {"stl_seasonal_strength": float(max(0, 1 - np.var(res.resid) / var))}


def plot_vm_heterogeneity(vms: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(vms["cpu_mean_pct"], bins=50, color=BLUE, edgecolor="white", linewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel("Середнє завантаження CPU віртуальної машини за час роботи, %")
    ax.set_ylabel("Кількість VM (лог. шкала)")
    med = vms["cpu_mean_pct"].median()
    ax.axvline(med, color=ORANGE, linestyle="--")
    ax.annotate(f"медіана {med:.1f}%", (med, ax.get_ylim()[1] * 0.5), xytext=(6, 0),
                textcoords="offset points", color=INK)
    ax.set_title("Неоднорідність навантаження окремих VM", loc="left")
    save(fig, out, "06_vm_heterogeneity")


def plot_vm_vs_cluster(c: pd.DataFrame, matrix: dict, vms: pd.DataFrame, out: Path) -> int:
    busy = vms[(vms.running_share > 0.99) & (vms.cpu_mean_pct.between(20, 60))]
    vm_id = int(busy.sort_values("cpu_std_pct", ascending=False).vm_id.iloc[0])
    idx = int(np.where(matrix["vm_ids"] == vm_id)[0][0])
    vm = pd.Series(matrix["cpu_pct"][idx], index=c.index)
    week = slice(c.index[0].normalize() + pd.Timedelta(days=7),
                 c.index[0].normalize() + pd.Timedelta(days=14))

    def norm(s):
        s = s[week]
        return (s - s.min()) / (s.max() - s.min())

    fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True)
    axes[0].plot(norm(c["cpu_usage_ghz"]), color=BLUE, linewidth=0.8)
    axes[0].set_ylabel("Кластер")
    axes[1].plot(norm(vm), color=ORANGE, linewidth=0.6)
    axes[1].set_ylabel(f"VM №{vm_id}")
    axes[1].set_xlabel("Дата (2013 р.)")
    fig.suptitle("CPU кластера та окремої VM за тиждень (нормовано до [0, 1])",
                 x=0.01, ha="left")
    save(fig, out, "07_vm_vs_cluster")
    return vm_id


def stats(c: pd.DataFrame) -> dict:
    out = {
        "period_start": str(c.index[0]), "period_end": str(c.index[-1]),
        "n_points": int(len(c)), "reporting_vms_min": int(c.reporting_vms.min()),
        "reporting_vms_max": int(c.reporting_vms.max()),
        "imputed_points": int(c.imputed.sum()),
    }
    for col in ["cpu_usage_ghz", "cpu_util_pct", "mem_usage_gb", "mem_util_pct",
                "net_total_mbs"]:
        s = c[col]
        out[col] = {"mean": s.mean(), "std": s.std(), "min": s.min(),
                    "p95": s.quantile(0.95), "max": s.max()}
        out[col]["adf_pvalue"] = float(
            adfuller(s.values, maxlag=STEPS_PER_DAY, result_object=False)[1])
    corr = c[list(METRICS)].corr(method="spearman")
    out["spearman_corr"] = corr.round(3).to_dict()
    return json.loads(json.dumps(out, default=float))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures/eda"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()

    c = pd.read_csv(args.data / "cluster_5min.csv", index_col=0, parse_dates=True)
    c.index = c.index.tz_localize("UTC").tz_convert(LOCAL_TZ).tz_localize(None)
    vms = pd.read_csv(args.data / "vm_summary.csv")
    matrix = dict(np.load(args.data / "vm_matrix.npz"))

    plot_overview(c, args.out)
    plot_daily_profile(c, args.out)
    plot_week_heatmap(c, args.out)
    result = stats(c)
    result.update(plot_acf(c, args.out))
    result.update(plot_stl(c, args.out))
    plot_vm_heterogeneity(vms, args.out)
    result["example_vm_id"] = plot_vm_vs_cluster(c, matrix, vms, args.out)
    result["vm_cpu_mean_pct_median"] = float(vms.cpu_mean_pct.median())
    result["vm_share_below_5pct"] = float((vms.cpu_mean_pct < 5).mean())
    result["vm_mostly_off"] = int((vms.running_share < 0.5).sum())

    (args.out / "eda_stats.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
