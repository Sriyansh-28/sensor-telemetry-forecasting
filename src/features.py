import numpy as np
import pandas as pd

from src import config


def add_temporal(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = out.index
    hour = idx.hour + idx.minute / 60.0
    dow = idx.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    return out


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for lag in config.LAGS:
        out[f"{config.TARGET}_lag{lag}"] = out[config.TARGET].shift(lag)
    return out


def add_rolling(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    base = out[config.TARGET].shift(1)
    for window in config.ROLL_WINDOWS:
        out[f"{config.TARGET}_rollmean{window}"] = base.rolling(window).mean()
        out[f"{config.TARGET}_rollstd{window}"] = base.rolling(window).std()
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_temporal(df)
    out = add_lags(out)
    out = add_rolling(out)
    out[f"{config.TARGET}_target"] = out[config.TARGET].shift(-config.HORIZON)
    out = out.dropna()
    return out
