import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import data, features, preprocess
from src.evaluate import record
from src.models import deep


def main() -> None:
    df = features.build_features(data.load_raw())
    splits = preprocess.split_frame(df)
    seq = preprocess.sequence_data(splits)
    actual = seq["y_scaler"].inverse_transform(seq["y_test"].reshape(-1, 1)).ravel()

    for name, build in [("lstm", deep.LSTMForecaster), ("tcn", deep.TCNForecaster)]:
        deep.set_seed()
        model = build(seq["n_features"])
        t = time.time()
        pred = deep.train_model(model, seq)
        m = record(name, actual, pred)
        print(f"{name:5s} RMSE={m['rmse']:.2f}  MAE={m['mae']:.2f}  nRMSE={m['nrmse']:.3f}  ({time.time()-t:.0f}s)")


if __name__ == "__main__":
    main()
