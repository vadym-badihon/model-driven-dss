from __future__ import annotations

from datetime import datetime, time
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

from src.config import load_config
from src.data.dataset import load_cluster

HISTORY_POINTS = 300
SHOW_HOURS = 6
TARGETS = {"CPU": "cpu_usage_ghz", "RAM": "mem_usage_gb", "Мережа": "net_total_mbs"}
SIGNALS = list(TARGETS.values())
ACTION_ICONS = {"додати": "🔺", "прибрати": "🔻", "залишити": "⏸️"}
INK, INK2, BLUE, ORANGE, GREEN = "#1f1f1f", "#6b6b6b", "#257de0", "#f47230", "#00b894"


@st.cache_data
def load_data() -> pd.DataFrame:
    cfg = load_config()
    return load_cluster(Path(cfg["data"]["cluster_csv"]), cfg["data"]["timezone"])


def build_history(data: pd.DataFrame, moment: pd.Timestamp, glitch: bool) -> list[dict]:
    window = data.loc[:moment, SIGNALS + ["reporting_vms"]].iloc[-HISTORY_POINTS:].copy()
    if glitch:
        share = 0.7
        window.iloc[-1, :3] *= share
        window.iloc[-1, 3] = int(window.iloc[-1, 3] * share)
    return [{"timestamp": t.isoformat(), **{c: float(row[c]) for c in SIGNALS},
             "reporting_vms": int(row["reporting_vms"])} for t, row in window.iterrows()]


def call(api: str, method: str, path: str, body: dict | None = None):
    try:
        r = requests.request(method, api.rstrip("/") + path, json=body, timeout=30)
    except requests.ConnectionError:
        return None, "API недоступний — запустіть: uvicorn src.api.main:app"
    if r.status_code != 200:
        return None, f"{r.status_code}: {r.json().get('detail', r.text)}"
    return r.json(), None


def plot(data, history, forecast, recommendation, target, label):
    unit = forecast["unit"]
    origin = pd.Timestamp(forecast["origin"])
    past = pd.Series({pd.Timestamp(p["timestamp"]): p[target] for p in history}).iloc[-SHOW_HOURS * 12:]
    future = data[target][origin:origin + pd.Timedelta(hours=1, minutes=10)]
    fc = pd.DataFrame(forecast["forecasts"])
    fc["timestamp"] = pd.to_datetime(fc["timestamp"])

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(past.index, past, color=INK, linewidth=1.2, label="Історія (надіслано в API)")
    ax.plot(future.index, future, color=INK2, linewidth=1, linestyle=":",
            label="Що було насправді (для порівняння)")
    ax.fill_between(fc["timestamp"], fc["value"], fc["upper"], color=ORANGE, alpha=0.15)
    ax.plot([origin, *fc["timestamp"]], [past.iloc[-1], *fc["value"]], color=BLUE, marker="o",
            linewidth=1.8, label="Прогноз")
    ax.plot(fc["timestamp"], fc["upper"], color=ORANGE, marker="^", linewidth=1.2,
            label="Верхня оцінка (квантиль 0.9)")
    if recommendation:
        capacity = recommendation["capacity_units"] * recommendation["unit_size"]
        ax.axhline(capacity, color=GREEN, linewidth=1.5, linestyle="--",
                   label=f"Потужність після рекомендації ({recommendation['capacity_units']} од.)")
    repaired = [pd.Timestamp(t) for t in forecast["repaired_points"] if pd.Timestamp(t) in past.index]
    if repaired:
        ax.scatter(repaired, past[repaired], color="#d62728", marker="x", s=60, zorder=4,
                   label="Збій моніторингу (API відновив значення)")
    ax.axvline(origin, color=INK2, linewidth=0.8)
    ax.set_ylabel(f"{label}, {unit}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e3e3e3", linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="Прогноз навантаження", layout="wide")
    st.title("Прогнозування навантаження серверної системи")
    data = load_data()

    with st.sidebar:
        st.header("Запит")
        api = st.text_input("Адреса API", "http://127.0.0.1:8000")
        label = st.radio("Ресурс", list(TARGETS), horizontal=True)
        target = TARGETS[label]
        first = (data.index[0] + pd.Timedelta(minutes=5 * (HISTORY_POINTS - 1))).date()
        day = st.date_input("Дата", datetime(2013, 9, 9).date(), min_value=first,
                            max_value=data.index[-1].date(), format="DD.MM.YYYY")
        clock = st.time_input("Час (останній момент історії)", time(16, 0), step=300)
        st.subheader("Поточний стан ресурсів")
        start = st.checkbox("Стартовий розрахунок (ресурси ще не виділено)", False)
        current = None if start else st.number_input("Виділено зараз, од.", 1, 1000, 20)
        since = None if start else st.number_input("Хвилин від останньої зміни", 0, 10000, 60, step=5)
        glitch = st.checkbox("Імітувати збій моніторингу в останній точці", False)
        run = st.button("Отримати прогноз і рекомендацію", type="primary", width="stretch")

    health, err = call(api, "GET", "/health")
    st.caption(f"Стан API: {'🟢 працює' if health else '🔴 ' + err}")

    moment = pd.Timestamp.combine(day, clock)
    if moment not in data.index or data.index.get_loc(moment) < HISTORY_POINTS - 1:
        st.warning("Для цього моменту немає 25 годин історії в датасеті — оберіть інший.")
        return

    if run:
        history = build_history(data, moment, glitch)
        forecast, err_f = call(api, "POST", "/forecast", {"target": target, "history": history})
        body = {"target": target, "history": history, "current_units": current,
                "minutes_since_last_action": since}
        rec, err_r = call(api, "POST", "/recommend", body)
        st.session_state.result = dict(target=target, label=label, history=history, forecast=forecast,
                                       rec=rec, errors=[e for e in (err_f, err_r) if e], body=body)

    result = st.session_state.get("result")
    if not result:
        st.info("Оберіть ресурс і момент часу ліворуч і натисніть кнопку.")
        return
    for e in result["errors"]:
        st.error(e)
    forecast, rec = result["forecast"], result["rec"]
    if not forecast:
        return

    if rec:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Рекомендація", f"{ACTION_ICONS[rec['action']]} {rec['action']}",
                  f"{rec['units']:+d} од." if rec["action"] == "додати"
                  else (f"{-rec['units']:+d} од." if rec["action"] == "прибрати" else None))
        c2.metric("Буде виділено", f"{rec['capacity_units']} од.")
        c2.caption(f"= {rec['capacity_units'] * rec['unit_size']:.0f} {rec['unit']}, потрібно {rec['required_units']} од.")
        c3.metric("Верхня оцінка на 30 хв", f"{rec['forecast_upper']:.0f} {rec['unit']}")
        c4.metric("Запас", f"{rec['margin']:.0%}")
        st.write(f"**Обґрунтування:** {rec['explanation']}. Потужність розраховано на "
                 f"{pd.Timestamp(rec['for_time']):%d.%m %H:%M}: за 30 хв нові ресурси встигають запрацювати.")
    if forecast["repaired_points"]:
        st.warning("Виявлено збій моніторингу, значення відновлено: "
                   + ", ".join(f"{pd.Timestamp(t):%d.%m %H:%M}" for t in forecast["repaired_points"]))

    st.pyplot(plot(data, result["history"], forecast, rec, result["target"], result["label"]))

    table = pd.DataFrame(forecast["forecasts"])
    table["timestamp"] = pd.to_datetime(table["timestamp"]).dt.strftime("%d.%m %H:%M")
    actual = data[result["target"]].reindex(pd.to_datetime(pd.DataFrame(forecast["forecasts"])["timestamp"]))
    table["actual"] = actual.to_numpy()
    st.dataframe(table.rename(columns={"horizon_min": "Горизонт, хв", "timestamp": "На момент",
                                       "value": "Прогноз", "upper": "Верхня оцінка",
                                       "actual": "Факт"}).round(1),
                 hide_index=True, width="stretch")

    with st.expander("Запит і відповідь API (JSON)"):
        body = dict(result["body"])
        body["history"] = f"[{len(result['history'])} точок, перша: {result['history'][0]}]"
        st.json({"POST /recommend — запит": body, "POST /forecast — відповідь": forecast,
                 "POST /recommend — відповідь": rec})


if __name__ == "__main__":
    main()
