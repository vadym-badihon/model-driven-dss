from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.dataset import chronological_split, load_cluster
from src.models.lgbm import LGBMForecaster

OUT_PATH = Path("models/lgbm_api.pkl")
STRATEGY = "LightGBM (квантиль)"


def main() -> None:
    cfg = load_config()
    results_dir = Path(cfg["output"]["results_dir"])
    selected = json.loads((results_dir / "selected_settings.json").read_text(encoding="utf-8"))["lightgbm"]
    decision = pd.read_csv(results_dir / "decision_test.csv")
    d, lgbm_cfg = cfg["decision"], cfg["lightgbm"]
    horizons = cfg["horizons"]["main"]
    assert d["lead_steps"] in horizons, "горизонт рекомендацій має бути серед основних"

    data = load_cluster(Path(cfg["data"]["cluster_csv"]), cfg["data"]["timezone"])
    split = chronological_split(data.index, cfg["split"]["train_days"], cfg["split"]["val_days"])

    def make(target, h, objective, extra=None, mode=selected["target_mode"]):
        params = dict(lgbm_cfg["params"], objective=objective, **(extra or {}))
        return LGBMForecaster(target, h, cfg["targets"], params, lgbm_cfg["num_boost_round"],
                              lgbm_cfg["early_stopping_rounds"], mode).fit(data, split.train, split.val)

    models, margins = {}, {}
    for target in cfg["targets"]:
        models[target] = {}
        for h in horizons:
            models[target][h] = {
                "median": make(target, h, selected["objective"]),
                "upper": make(target, h, "quantile", {"alpha": d["quantile"]}, "delta"),
            }
            print(f"  {target:15s} h={5 * h:3d} хв готово")
        row = decision[(decision.target == target) & (decision.strategy == STRATEGY)
                       & (decision.scale_down_after == d["scale_down_after"])]
        margins[target] = float(row.margin.iloc[0])

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model": "LightGBM",
        "targets": cfg["targets"],
        "horizons": horizons,
        "quantile": d["quantile"],
        "timezone": cfg["data"]["timezone"],
        "train_period": [str(split.train[0]), str(split.train[-1])],
        "val_period": [str(split.val[0]), str(split.val[-1])],
        "decision": {"lead_steps": d["lead_steps"], "units": d["units"], "margins": margins,
                     "scale_down_after": d["scale_down_after"], "min_interval": d["min_interval"]},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        pickle.dump({"models": models, "meta": meta}, f)
    print(f"Збережено {OUT_PATH}; запаси для рекомендацій: {margins}")


if __name__ == "__main__":
    main()
