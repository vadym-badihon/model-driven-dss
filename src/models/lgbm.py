from __future__ import annotations

import lightgbm as lgb
import pandas as pd

from src.data.dataset import origins_within
from src.features.build_features import make_features
from src.models.base import Forecaster


class LGBMForecaster(Forecaster):
    name = "LightGBM"

    def __init__(self, target, horizon, signals, params, num_boost_round=2000,
                 early_stopping_rounds=100, target_mode="delta"):
        super().__init__(target, horizon)
        self.signals = signals
        self.params = params
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.target_mode = target_mode
        self.model = None

    def _features(self, data):
        return make_features(data, self.signals, self.target, self.horizon)

    def _label(self, data):
        future = data[self.target].shift(-self.horizon)
        return future - data[self.target] if self.target_mode == "delta" else future

    def fit(self, data, train, val):
        X, y = self._features(data), self._label(data)
        train_rows = X.loc[origins_within(train, self.horizon)].dropna().index
        val_rows = X.loc[origins_within(val, self.horizon)].dropna().index
        dtrain = lgb.Dataset(X.loc[train_rows], y.loc[train_rows])
        dval = lgb.Dataset(X.loc[val_rows], y.loc[val_rows], reference=dtrain)
        self.model = lgb.train(
            self.params, dtrain, num_boost_round=self.num_boost_round, valid_sets=[dval],
            callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
        )
        return self

    def predict(self, data, origins):
        X = self._features(data).loc[origins]
        pred = pd.Series(self.model.predict(X, num_iteration=self.model.best_iteration), index=origins)
        if self.target_mode == "delta":
            pred += data[self.target].reindex(origins)
        return pred

    def feature_importance(self) -> pd.Series:
        gain = self.model.feature_importance(importance_type="gain")
        return pd.Series(gain, index=self.model.feature_name()).sort_values(ascending=False)
