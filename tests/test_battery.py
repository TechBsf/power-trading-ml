import numpy as np
import pandas as pd
import pytest

from ptml.battery import Battery, backtest_strategy, optimise_day, risk_report, settle

BAT = Battery()


def test_buys_low_sells_high():
    p = np.array([20.0] * 6 + [100.0] * 6 + [20.0] * 6 + [150.0] * 6)
    s = optimise_day(p)
    assert s["charge"].iloc[:6].sum() > 0
    assert s["discharge"].iloc[18:].sum() > 0
    assert settle(s, p) > 0


def test_physical_constraints():
    p = np.random.default_rng(0).normal(60, 40, 24)
    s = optimise_day(p)
    assert ((s["charge"] > 1e-6) & (s["discharge"] > 1e-6)).sum() == 0
    assert s["soc"].between(-1e-6, BAT.energy_mwh + 1e-6).all()
    assert s["soc"].iloc[-1] == pytest.approx(BAT.soc0 * BAT.energy_mwh, abs=1e-6)
    assert s["discharge"].sum() <= BAT.max_cycles_per_day * BAT.energy_mwh + 1e-6
    assert s[["charge", "discharge"]].max().max() <= BAT.power_mw + 1e-6


def test_flat_prices_do_nothing():
    s = optimise_day(np.full(24, 50.0))
    assert s["discharge"].sum() == pytest.approx(0, abs=1e-6)


def test_perfect_foresight_is_an_upper_bound(df):
    prices = df["price"].iloc[: 24 * 20]
    noisy = prices + np.random.default_rng(0).normal(0, 25, len(prices))
    pf = backtest_strategy(prices, prices)
    fc = backtest_strategy(prices, noisy)
    assert (pf.loc[fc.index] >= fc - 1e-6).all()
    rep = risk_report(fc, pf)
    assert rep["capture_ratio_vs_perfect_foresight"] <= 1 + 1e-9
    assert rep["max_drawdown_eur"] <= 0


def test_handles_dst_days():
    idx = pd.date_range("2024-03-30", "2024-04-01", freq="1h", tz="Europe/Paris", inclusive="left")
    prices = pd.Series(np.linspace(10, 90, len(idx)), index=idx)
    pnl = backtest_strategy(prices, prices)
    assert len(pnl) == 2
