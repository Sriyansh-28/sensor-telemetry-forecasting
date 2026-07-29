import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src import config


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class _Chomp(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x):
        return x[:, :, :-self.size].contiguous() if self.size > 0 else x


class _TCNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, padding=pad, dilation=dilation),
            _Chomp(pad), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, kernel, padding=pad, dilation=dilation),
            _Chomp(pad), nn.ReLU(), nn.Dropout(dropout),
        )
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        return self.relu(out + res)


class TCNForecaster(nn.Module):
    def __init__(self, n_features: int, channels=(64, 64, 64), kernel: int = 3, dropout: float = 0.2):
        super().__init__()
        blocks = []
        c_in = n_features
        for i, c_out in enumerate(channels):
            blocks.append(_TCNBlock(c_in, c_out, kernel, dilation=2 ** i, dropout=dropout))
            c_in = c_out
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Linear(c_in, 1)

    def forward(self, x):
        out = self.tcn(x.transpose(1, 2))
        return self.head(out[:, :, -1]).squeeze(-1)


def _loader(x, y, batch: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


def train_model(model: nn.Module, seq: dict, epochs: int = 40, batch: int = 64,
                lr: float = 1e-3, patience: int = 6) -> np.ndarray:
    set_seed()
    train_dl = _loader(seq["x_train"], seq["y_train"], batch, shuffle=True)
    val_dl = _loader(seq["x_val"], seq["y_val"], batch, shuffle=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_state, best_val, waited = None, np.inf, 0
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = np.mean([loss_fn(model(xb), yb).item() for xb, yb in val_dl])
        if val_loss < best_val - 1e-5:
            best_val, best_state, waited = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scaled = model(torch.from_numpy(seq["x_test"])).numpy().reshape(-1, 1)
    return seq["y_scaler"].inverse_transform(scaled).ravel()
