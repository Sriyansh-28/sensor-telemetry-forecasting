import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate, features, preprocess
from src.evaluate import record
from src.models import baselines, deep


def main() -> None:
    df = features.build_features(data.load_raw())
    splits = preprocess.split_frame(df)
    seq = preprocess.sequence_data(splits)

    p = baselines.persistence(splits)
    record("naive", p["actual"], p["pred"])

    t = time.time()
    a = baselines.arima(splits)
    record("arima", a["actual"], a["pred"])
    print(f"arima{a['order']} fitted ({time.time()-t:.0f}s)")

    actual = seq["y_scaler"].inverse_transform(seq["y_test"].reshape(-1, 1)).ravel()
    for name, build in [("lstm", deep.LSTMForecaster), ("tcn", deep.TCNForecaster)]:
        deep.set_seed()
        record(name, actual, deep.train_model(build(seq["n_features"]), seq))

    table = evaluate.results_table()
    best = table.iloc[0]["model"]
    evaluate.plot_rmse_bar(config.RESULTS_DIR / "rmse_comparison.png")
    evaluate.plot_predictions(best, config.RESULTS_DIR / "best_pred_vs_actual.png")

    print("\n" + table.to_string(index=False))
    print(f"\nbest model: {best}")


if __name__ == "__main__":
    main()
