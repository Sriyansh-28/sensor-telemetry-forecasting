import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data, features, preprocess
from src.evaluate import record
from src.models import baselines


def main() -> None:
    df = features.build_features(data.load_raw())
    splits = preprocess.split_frame(df)

    p = baselines.persistence(splits)
    m = record("naive", p["actual"], p["pred"])
    print(f"naive   RMSE={m['rmse']:.2f}  MAE={m['mae']:.2f}  nRMSE={m['nrmse']:.3f}")

    t = time.time()
    a = baselines.arima(splits)
    m = record("arima", a["actual"], a["pred"])
    print(f"arima{a['order']} RMSE={m['rmse']:.2f}  MAE={m['mae']:.2f}  nRMSE={m['nrmse']:.3f}  ({time.time()-t:.0f}s)")


if __name__ == "__main__":
    main()
