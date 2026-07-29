from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config


TARGET_COL = f"{config.TARGET}_target"


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c != TARGET_COL]


def split_frame(df: pd.DataFrame) -> Splits:
    n = len(df)
    n_train = int(n * config.TRAIN_FRAC)
    n_val = int(n * config.VAL_FRAC)
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train + n_val]
    test = df.iloc[n_train + n_val:]
    return Splits(train, val, test)


def baseline_series(splits: Splits) -> dict:
    return {
        "train_target": splits.train[config.TARGET].astype(float),
        "test_persistence": splits.test[config.TARGET].astype(float).values,
        "test_actual": splits.test[TARGET_COL].astype(float).values,
        "test_index": splits.test.index,
    }


def _windows(features: np.ndarray, target: np.ndarray, lookback: int):
    xs, ys = [], []
    for t in range(lookback - 1, len(features)):
        xs.append(features[t - lookback + 1:t + 1])
        ys.append(target[t])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def sequence_data(splits: Splits) -> dict:
    cols = feature_columns(splits.train)
    x_scaler = StandardScaler().fit(splits.train[cols].values)
    y_scaler = StandardScaler().fit(splits.train[[TARGET_COL]].values)

    def prep(part: pd.DataFrame):
        xf = x_scaler.transform(part[cols].values)
        yt = y_scaler.transform(part[[TARGET_COL]].values).ravel()
        return _windows(xf, yt, config.LOOKBACK)

    x_train, y_train = prep(splits.train)
    x_val, y_val = prep(splits.val)
    x_test, y_test = prep(splits.test)

    return {
        "x_train": x_train, "y_train": y_train,
        "x_val": x_val, "y_val": y_val,
        "x_test": x_test, "y_test": y_test,
        "y_scaler": y_scaler,
        "n_features": len(cols),
        "test_index": splits.test.index[config.LOOKBACK - 1:],
    }
