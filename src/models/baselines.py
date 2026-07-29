import warnings

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from src import config, evaluate, preprocess


def persistence(splits) -> dict:
    base = preprocess.baseline_series(splits)
    off = evaluate.EVAL_OFFSET
    return {
        "actual": base["test_actual"][off:],
        "pred": base["test_persistence"][off:],
        "index": base["test_index"][off:],
    }


def _select_order(series: np.ndarray) -> tuple:
    best_order, best_aic = (1, 1, 1), np.inf
    for p in (1, 2, 3):
        for d in (0, 1):
            for q in (0, 1, 2):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        aic = ARIMA(series, order=(p, d, q)).fit().aic
                    if aic < best_aic:
                        best_aic, best_order = aic, (p, d, q)
                except Exception:
                    continue
    return best_order


def arima(splits) -> dict:
    train = splits.train[config.TARGET].astype(float).values
    test_now = splits.test[config.TARGET].astype(float).values
    actual = splits.test[preprocess.TARGET_COL].astype(float).values

    order = _select_order(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(train, order=order).fit()

    preds = np.empty(len(test_now), dtype=float)
    for i in range(len(test_now)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = res.append([test_now[i]], refit=False)
            preds[i] = res.forecast(steps=config.HORIZON)[-1]

    off = evaluate.EVAL_OFFSET
    return {"actual": actual[off:], "pred": preds[off:], "order": order}
