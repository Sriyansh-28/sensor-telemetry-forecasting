import numpy as np
import pandas as pd

from src import config

METRICS_CSV = config.RESULTS_DIR / "metrics.csv"
EVAL_OFFSET = config.LOOKBACK - 1


def rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - pred)))


def compute(actual, pred) -> dict:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    r = rmse(a, p)
    return {"rmse": r, "mae": mae(a, p), "nrmse": r / a.mean()}


def record(name: str, actual, pred) -> dict:
    m = compute(actual, pred)
    row = {"model": name, "rmse": round(m["rmse"], 3), "mae": round(m["mae"], 3), "nrmse": round(m["nrmse"], 4)}
    if METRICS_CSV.exists():
        df = pd.read_csv(METRICS_CSV)
        df = df[df["model"] != name]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df = df.sort_values("rmse").reset_index(drop=True)
    df.to_csv(METRICS_CSV, index=False)
    np.savez(config.RESULTS_DIR / f"pred_{name}.npz", actual=np.asarray(actual, dtype=float), pred=np.asarray(pred, dtype=float))
    return m


def results_table() -> pd.DataFrame:
    return pd.read_csv(METRICS_CSV).sort_values("rmse").reset_index(drop=True)


def plot_rmse_bar(path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = results_table()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(df["model"], df["rmse"], color="#4C72B0")
    ax.set_ylabel("RMSE (Wh)")
    ax.set_title("Test RMSE by model (lower is better)")
    for b, v in zip(bars, df["rmse"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_predictions(name: str, path, window: int = 300) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(config.RESULTS_DIR / f"pred_{name}.npz")
    actual = data["actual"][:window]
    pred = data["pred"][:window]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(actual, label="actual", color="#333333", linewidth=1.2)
    ax.plot(pred, label=f"{name} forecast", color="#C44E52", linewidth=1.2, alpha=0.8)
    ax.set_xlabel(f"test step (10-min intervals, first {window})")
    ax.set_ylabel("Appliances (Wh)")
    ax.set_title(f"Predicted vs actual ({config.HORIZON * 10}-min ahead) — {name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
