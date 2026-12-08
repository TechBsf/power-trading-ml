"""Walk-forward backtest with monthly recalibration (no look-ahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .features import build_features, naive_forecast
from .models import GBM, LEAR, MLP, conformalize


def walk_forward(
    df: pd.DataFrame,
    test_start: str,
    test_end: str | None = None,
    train_days: dict[str, int] | None = None,
    calib_days: int = 60,
    models: tuple[str, ...] = ("lear", "lgbm", "mlp"),
    verbose: bool = True,
) -> pd.DataFrame:
    windows = {"lear": 365, "lgbm": 3 * 365, "mlp": 3 * 365}
    windows.update(train_days or {})
    X = build_features(df)
    # drop a fundamental that the source did not publish for most of the history
    X = X.loc[:, X.loc[X.index >= pd.Timestamp(test_start, tz=df.index.tz)].notna().mean() > 0.8]
    y = df["price"]
    ok = X.notna().all(axis=1) & y.notna()
    out = pd.DataFrame(index=df.index)
    out["price"] = y
    out["naive"] = naive_forecast(df)
    tz = df.index.tz
    end = pd.Timestamp(test_end, tz=tz) if test_end else df.index.max()
    months = pd.date_range(pd.Timestamp(test_start, tz=tz), end, freq="MS")
    for m0 in months:
        m1 = m0 + pd.offsets.MonthBegin(1)
        past = ok & (df.index < m0)
        te = ok & (df.index >= m0) & (df.index < m1) & (df.index <= end)
        if not te.any():
            continue

        def window(name: str, past=past, m0=m0):
            return past & (df.index >= m0 - pd.Timedelta(days=windows[name]))

        tr = window("lgbm")
        cal = tr & (df.index >= m0 - pd.Timedelta(days=calib_days))
        fit = tr & ~cal
        if "lear" in models:
            w = window("lear")
            out.loc[te, "lear"] = LEAR().fit(X[w], y[w]).predict(X[te])
        if "lgbm" in models:
            g = GBM().fit(X[fit], y[fit])
            out.loc[te, "lgbm"] = g.predict(X[te])
            q = conformalize(g.predict_quantiles(X[te]), y[cal].to_numpy(), g.predict_quantiles(X[cal]))
            for col in q:
                out.loc[te, col] = q[col].to_numpy()
        if "mlp" in models:
            w = window("mlp")
            out.loc[te, "mlp"] = MLP().fit(X[w], y[w]).predict(X[te])
        if verbose:
            print(f"{m0:%Y-%m} trained on {int(tr.sum())} h, tested on {int(te.sum())} h", flush=True)
    present = [m for m in models if m in out]
    if present:
        out["ensemble"] = out[present].mean(axis=1)
    return out.loc[out[present[0] if present else "naive"].notna()]


def score(pred: pd.DataFrame) -> pd.DataFrame:
    y = pred["price"]
    rows = {}
    cols = [c for c in ("naive", "lear", "lgbm", "mlp", "ensemble") if c in pred]
    base = M.mae(y, pred["naive"])
    for c in cols:
        rows[c] = {"MAE": M.mae(y, pred[c]), "RMSE": M.rmse(y, pred[c]),
                   "sMAPE_%": M.smape(y, pred[c]), "rMAE": M.mae(y, pred[c]) / base}
        if c != "naive":
            rows[c]["DM_pvalue_vs_naive"] = M.diebold_mariano(y, pred["naive"], pred[c])[1]
    return pd.DataFrame(rows).T


def score_probabilistic(pred: pd.DataFrame) -> dict:
    y = pred["price"]
    return {
        "pinball_q10": M.pinball(y, pred["q10"], 0.1),
        "pinball_q50": M.pinball(y, pred["q50"], 0.5),
        "pinball_q90": M.pinball(y, pred["q90"], 0.9),
        "coverage_80": M.coverage(y, pred["q10"], pred["q90"]),
        "mean_width_80_eur": float(np.mean(pred["q90"] - pred["q10"])),
    }
