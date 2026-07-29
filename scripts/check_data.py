import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, features, preprocess


def main() -> None:
    raw = data.load_raw()
    print("RAW DATA")
    print(f"  shape:        {raw.shape}")
    print(f"  range:        {raw.index.min()} -> {raw.index.max()}")
    print(f"  freq:         {raw.index.freq}")
    print(f"  target col:   {config.TARGET}")
    print(f"  missing vals: {int(raw.isna().sum().sum())}")

    feat = features.build_features(raw)
    print("\nFEATURE FRAME")
    print(f"  shape:        {feat.shape}")
    print(f"  n features:   {len(preprocess.feature_columns(feat))}")
    print(f"  horizon:      {config.HORIZON} steps ({config.HORIZON * 10} min ahead)")
    added = [c for c in feat.columns if c not in raw.columns and c != preprocess.TARGET_COL]
    print(f"  engineered:   {added}")

    splits = preprocess.split_frame(feat)
    print("\nCHRONOLOGICAL SPLIT (no shuffle)")
    for name, part in [("train", splits.train), ("val", splits.val), ("test", splits.test)]:
        print(f"  {name:5s} {len(part):6d} rows  {part.index.min()} -> {part.index.max()}")

    base = preprocess.baseline_series(splits)
    print("\nBASELINE ARRAYS")
    print(f"  test_actual:      {base['test_actual'].shape}")
    print(f"  test_persistence: {base['test_persistence'].shape}")

    seq = preprocess.sequence_data(splits)
    print("\nSEQUENCE TENSORS (scaler fit on train only)")
    print(f"  x_train: {seq['x_train'].shape}  y_train: {seq['y_train'].shape}")
    print(f"  x_val:   {seq['x_val'].shape}  y_val:   {seq['y_val'].shape}")
    print(f"  x_test:  {seq['x_test'].shape}  y_test:  {seq['y_test'].shape}")
    print(f"  lookback: {config.LOOKBACK} steps  n_features: {seq['n_features']}")


if __name__ == "__main__":
    main()
