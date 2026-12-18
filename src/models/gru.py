from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from src.data.dataset import origins_within
from src.models.base import Forecaster


class _Net(nn.Module):
    def __init__(self, n_inputs: int, hidden_size: int, n_outputs: int):
        super().__init__()
        self.gru = nn.GRU(n_inputs, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, n_outputs)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class GRUForecaster(Forecaster):
    name = "GRU"
    _cache: dict = {}

    def __init__(self, target, horizon, signals, window=72, hidden_size=64, max_horizon=72,
                 lr=1e-3, batch_size=256, max_epochs=60, patience=6, seed=42):
        super().__init__(target, horizon)
        self.signals = signals
        self.window = window
        self.hidden_size = hidden_size
        self.max_horizon = max_horizon
        self.lr, self.batch_size = lr, batch_size
        self.max_epochs, self.patience, self.seed = max_epochs, patience, seed
        self.state = None

    def _inputs(self, data):
        x = (data[self.signals] - self.state["mean"]) / self.state["std"]
        minutes = data.index.hour * 60 + data.index.minute
        x["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
        x["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)
        return x.to_numpy(dtype=np.float32)

    def _windows(self, x, positions):
        all_windows = sliding_window_view(x, (self.window, x.shape[1]))[:, 0]
        return all_windows[positions - self.window + 1]

    def _labels(self, y, positions):
        steps = np.arange(1, self.max_horizon + 1)
        return ((y[positions[:, None] + steps] - y[positions][:, None]) / self.state["scale"]
                ).astype(np.float32)

    def _positions(self, data, part):
        origins = origins_within(part, self.max_horizon)
        pos = data.index.get_indexer(origins)
        return pos[pos >= self.window - 1]

    def fit(self, data, train, val):
        key = (self.target, self.window, self.hidden_size, self.max_horizon, train[-1])
        if key in GRUForecaster._cache:
            self.state = GRUForecaster._cache[key]
            return self
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        tr = data.loc[train]
        self.state = {"mean": tr[self.signals].mean(), "std": tr[self.signals].std(),
                      "scale": float(tr[self.target].std())}
        x, y = self._inputs(data), data[self.target].to_numpy(dtype=np.float64)
        p_tr, p_val = self._positions(data, train), self._positions(data, val)
        X_tr, Y_tr = torch.from_numpy(self._windows(x, p_tr)), torch.from_numpy(self._labels(y, p_tr))
        X_val, Y_val = torch.from_numpy(self._windows(x, p_val)), torch.from_numpy(self._labels(y, p_val))

        net = _Net(x.shape[1], self.hidden_size, self.max_horizon)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = nn.L1Loss()
        gen = torch.Generator().manual_seed(self.seed)
        best_loss, best_weights, bad_epochs, history = np.inf, None, 0, []
        for epoch in range(self.max_epochs):
            net.train()
            for idx in torch.randperm(len(X_tr), generator=gen).split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(net(X_tr[idx]), Y_tr[idx])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val_loss = loss_fn(net(X_val), Y_val).item()
            history.append(val_loss)
            if val_loss < best_loss - 1e-5:
                best_loss, bad_epochs = val_loss, 0
                best_weights = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        net.load_state_dict(best_weights)
        self.state.update({"net": net, "epochs": epoch + 1, "best_epoch": int(np.argmin(history)) + 1,
                           "val_history": history})
        GRUForecaster._cache[key] = self.state
        return self

    def predict(self, data, origins):
        x, y = self._inputs(data), data[self.target].to_numpy(dtype=np.float64)
        pos = data.index.get_indexer(origins)
        net = self.state["net"]
        with torch.no_grad():
            out = net(torch.from_numpy(self._windows(x, pos))).numpy()
        delta = out[:, self.horizon - 1] * self.state["scale"]
        return pd.Series(y[pos] + delta, index=origins)
