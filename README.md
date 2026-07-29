# Sensor Telemetry Forecasting

**[▶ Live demo](https://sensor-telemetry-forecasting-bysri.streamlit.app/)** — scrub the held-out test window and compare each model's 60-minute-ahead forecast against actual telemetry.

Forecasting machine/environmental **sensor telemetry 60 minutes ahead** from multivariate historical readings — the kind of predictive signal an operations or condition-monitoring system would track. The project deliberately pits **classical baselines against deep learning on an identical, leakage-free test set** and reports the honest winner.

**Headline finding:** a Temporal Convolutional Network wins, but only marginally over ARIMA — and an LSTM roughly ties ARIMA. On this spiky signal a well-chosen classical model is competitive with deep learning, and that is reported rather than tuned away.

## Results

All models forecast the same target (`Appliances`, in Wh) at the same test timestamps. RMSE/MAE are in Wh; nRMSE = RMSE / mean(actual).

| Rank | Model | RMSE (Wh) | MAE (Wh) | nRMSE |
|------|-------|-----------|----------|-------|
| 1 | **TCN** | **79.84** | 40.34 | 0.823 |
| 2 | LSTM | 80.89 | 46.70 | 0.834 |
| 3 | ARIMA(3,0,2) | 81.66 | 42.34 | 0.842 |
| 4 | naive (persistence) | 101.80 | 46.31 | 1.050 |

![RMSE by model](results/rmse_comparison.png)

![Predicted vs actual](results/best_pred_vs_actual.png)

The naive baseline's nRMSE above 1 shows the signal is genuinely hard: appliance energy spikes are near-random at a 60-minute horizon. Every model captures the daily rhythm but under-shoots the sharp peaks — the honest limitation of the task, not of one architecture.

## Dataset

**UCI Appliances Energy Prediction** — 19,735 readings at 10-minute resolution over ~4.5 months from a monitored house: temperature and humidity from 9 rooms (`T1..T9`, `RH_1..RH_9`) plus outdoor weather (temperature, pressure, humidity, wind, visibility, dewpoint). Target: `Appliances` energy use (Wh).

- Downloaded programmatically (no auth) from the UCI repository; the CSV is git-ignored and re-fetched on demand.
- The two random-noise columns (`rv1`, `rv2`) the authors added as an overfitting trap are dropped.
- Free for research/educational use with citation:

> L. M. Candanedo, V. Feldheim, D. Deramaix. *Data driven prediction models of energy use of appliances in a low-energy house.* Energy and Buildings, 2017.

## Approach

- **Horizon:** 6 steps = 60 minutes ahead. **Lookback:** 24 steps = 4 hours for the sequence models.
- **Split:** chronological 70 / 15 / 15 train / val / test, no shuffling.
- **Models:** naive persistence, ARIMA (order auto-selected by AIC, expanding-window walk-forward), LSTM, TCN (dilated causal convolutions). The deep models are built in PyTorch.
- **Metrics:** RMSE, MAE, and nRMSE, written to `results/metrics.csv`.

### Feature engineering (and why)

| Feature | Rationale |
|---------|-----------|
| `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` | Appliance use is strongly daily/weekly; cyclical encoding avoids the artificial 23→0 discontinuity. |
| `Appliances_lag{1,2,3,6}` | Short-horizon autocorrelation — recent consumption predicts near-future consumption. |
| `Appliances_rollmean{6,18}`, `Appliances_rollstd{6,18}` | 1-hour and 3-hour trend and volatility context around the current reading. |

### Leakage controls (explicit)

- **Chronological split, no shuffling** — the test set is strictly future relative to train.
- **Lag/rolling features use only past rows** via `shift`; rolling statistics are computed off `shift(1)` so the current value never leaks into its own feature.
- **Scaler fit on the training split only**, then applied to validation and test.
- **ARIMA walk-forward** conditions only on observed history up to each step before forecasting ahead.
- **All models evaluated on identical target timestamps** (baselines are trimmed by the lookback window so no model gets an easier test set).

## Repo structure

```
src/
  config.py        paths, seed, horizon, split ratios, feature params
  data.py          download + load + clean the raw CSV
  features.py      lag, rolling, and temporal features (leakage-safe)
  preprocess.py    chronological split, train-only scaler, sequence windows
  evaluate.py      RMSE/MAE/nRMSE, results table, plots
  models/
    baselines.py   naive persistence + ARIMA
    deep.py        LSTM + TCN with seeded, early-stopped training
scripts/
  check_data.py    prove the pipeline runs on real data
  run_baselines.py naive + ARIMA
  run_deep.py      LSTM + TCN
  run_all.py       full pipeline + plots (single entry point)
notebooks/
  results.ipynb    narrative walkthrough of the comparison
app.py             Streamlit demo (interactive forecast explorer)
results/           metrics.csv, predictions, plots
```

## Setup

To reproduce the models end to end (Python 3.11 recommended):

```bash
pip install -r requirements-train.txt
```

Torch is CPU-only here; the full pipeline runs on a laptop in a few minutes.

The lightweight `requirements.txt` (streamlit + numpy/pandas/matplotlib) is only what the demo app needs — it reads the precomputed `results/`, so it installs in seconds and is what the hosted Streamlit deploy uses.

## Run

```bash
# End to end: download data, run all models, write metrics + plots
python scripts/run_all.py

# Or stage by stage
python scripts/check_data.py       # verify the data pipeline
python scripts/run_baselines.py    # naive + ARIMA
python scripts/run_deep.py         # LSTM + TCN
```

Outputs land in `results/` (`metrics.csv`, `pred_*.npz`, `rmse_comparison.png`, `best_pred_vs_actual.png`).

## Interactive demo

```bash
streamlit run app.py
```

Pick a model, scrub through the held-out test window, and compare the 60-minute-ahead forecast against actual telemetry with live per-window RMSE/MAE. The app reads the precomputed predictions in `results/`, so run `scripts/run_all.py` once first.

### Deploy (Streamlit Community Cloud)

Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, click **New app**, select this repository, set the branch to `main` and the main file to `app.py`, and deploy. The app runs on the committed artifacts in `results/` (no training on the server), so it comes up in seconds and needs no data download.

## Reproducibility

Fixed seed (42) across `random`, NumPy, and PyTorch; deterministic algorithms enabled; exactly-pinned `requirements-train.txt`; deep-model training uses early stopping on validation loss so results do not depend on a hand-picked epoch count.
