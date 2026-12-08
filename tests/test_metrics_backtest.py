import numpy as np
import pandas as pd

from ptml import metrics as M
from ptml.backtest import score, score_probabilistic, walk_forward


def test_pinball_and_coverage():
    y = np.array([1.0, 2.0, 3.0])
    assert M.pinball(y, y, 0.9) == 0
    assert M.coverage(y, y - 1, y + 1) == 1.0


def test_dm_detects_better_forecast():
    idx = pd.date_range("2024-01-01", periods=24 * 60, freq="1h")
    rng = np.random.default_rng(0)
    y = pd.Series(rng.normal(50, 10, len(idx)), index=idx)
    good = y + rng.normal(0, 1, len(idx))
    bad = y + rng.normal(0, 10, len(idx))
    assert M.diebold_mariano(y, bad, good)[1] < 0.01
    assert M.diebold_mariano(y, good, bad)[1] > 0.99


def test_walk_forward_end_to_end(df):
    pred = walk_forward(df, "2023-06-01", "2023-07-31", train_days={"lear": 120, "lgbm": 120}, calib_days=20,
                        models=("lear", "lgbm"), verbose=False)
    assert pred.index.min() >= pd.Timestamp("2023-06-01", tz=df.index.tz)
    s = score(pred)
    assert s.loc["lgbm", "rMAE"] < 1.0
    p = score_probabilistic(pred)
    assert 0.5 < p["coverage_80"] <= 1.0
