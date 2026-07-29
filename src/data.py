import urllib.request

import pandas as pd

from src import config


def download() -> None:
    if config.RAW_CSV.exists():
        return
    config.DATA_DIR.mkdir(exist_ok=True)
    urllib.request.urlretrieve(config.DATA_URL, config.RAW_CSV)


def load_raw() -> pd.DataFrame:
    download()
    df = pd.read_csv(config.RAW_CSV, parse_dates=["date"])
    df = df.rename(columns={"date": "timestamp"})
    df = df.sort_values("timestamp").set_index("timestamp")
    df = df.drop(columns=[c for c in config.DROP_COLS if c in df.columns])
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.asfreq("10min")
    df = df.interpolate(method="time").ffill().bfill()
    return df
