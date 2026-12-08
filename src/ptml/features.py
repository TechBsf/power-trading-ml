"""Feature engineering without look-ahead.

The day-ahead auction for delivery day D closes at 12:00 on D-1. At that time:
- every price of D-1 is known (cleared on D-2), so price lags >= 24 h are safe;
- realised load / wind / solar are only known up to the morning of D-1, so fundamentals are
  lagged by >= 48 h.
`tests/test_features.py` checks this contract by perturbing the future.
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

PRICE_LAGS = (24, 48, 72, 168)
FUND_LAGS = (48, 168)
FUNDAMENTALS = ("load", "wind", "solar", "nuclear")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    idx = df.index
    X["hour"] = idx.hour
    X["dow"] = idx.dayofweek
    X["month"] = idx.month
    fr_holidays = holidays.France(years=range(idx.year.min(), idx.year.max() + 1))
    X["holiday"] = np.isin(idx.date, list(fr_holidays.keys())).astype(int)
    X["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    X["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)

    p = df["price"]
    for lag in PRICE_LAGS:
        X[f"price_lag{lag}"] = p.shift(lag)
    last_day = p.shift(24).rolling(24, min_periods=12)
    X["price_d1_mean"] = last_day.mean()
    X["price_d1_min"] = last_day.min()
    X["price_d1_max"] = last_day.max()
    X["price_w1_std"] = p.shift(24).rolling(168, min_periods=48).std()

    for col in FUNDAMENTALS:
        if col in df:
            for lag in FUND_LAGS:
                X[f"{col}_lag{lag}"] = df[col].shift(lag)
    if {"load", "wind", "solar"} <= set(df.columns):
        resid = df["load"] - df["wind"] - df["solar"]
        X["residual_load_lag48"] = resid.shift(48)
        X["residual_load_lag168"] = resid.shift(168)
    return X


def naive_forecast(df: pd.DataFrame) -> pd.Series:
    """Standard EPF naive benchmark: same hour last week on Mon/Sat/Sun, else yesterday."""
    p = df["price"]
    weekly = df.index.dayofweek.isin([0, 5, 6])
    return pd.Series(np.where(weekly, p.shift(168), p.shift(24)), index=df.index, name="naive")
