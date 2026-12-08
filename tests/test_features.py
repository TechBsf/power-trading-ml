import numpy as np
import pandas as pd

from ptml.features import build_features, naive_forecast


def test_no_lookahead(df):
    """Changing anything from noon D-1 onwards must not change the features of day D."""
    X = build_features(df)
    day = pd.Timestamp("2023-05-10", tz=df.index.tz)
    cutoff = day - pd.Timedelta(hours=12)
    shocked = df.copy()
    future = shocked.index >= day
    shocked.loc[future, "price"] += 1000.0
    fund_future = shocked.index >= cutoff
    for c in ("load", "wind", "solar", "nuclear"):
        shocked.loc[fund_future, c] *= 3
    X2 = build_features(shocked)
    rows = (df.index >= day) & (df.index < day + pd.Timedelta(days=1))
    pd.testing.assert_frame_equal(X[rows], X2[rows])


def test_naive_uses_last_week_on_monday(df):
    f = naive_forecast(df)
    monday = df.index[(df.index.dayofweek == 0)][200]
    assert f.loc[monday] == df["price"].shift(168).loc[monday]


def test_calendar_features(df):
    X = build_features(df)
    assert X["hour"].between(0, 23).all()
    assert np.allclose(X["hour_sin"] ** 2 + X["hour_cos"] ** 2, 1)
    jan1 = X.index[(X.index.month == 1) & (X.index.day == 1)]
    assert (X.loc[jan1, "holiday"] == 1).all()
