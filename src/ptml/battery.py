"""Battery arbitrage on the day-ahead market as a mixed-integer linear program (PuLP + CBC).

Decision variables per hour t: charge c_t, discharge d_t (MW), state of charge s_t (MWh),
and a binary u_t that forbids charging and discharging in the same hour.

    max  sum_t p_t (d_t - c_t) - k * d_t
    s.t. s_t = s_{t-1} + eta_c c_t - d_t / eta_d
         0 <= c_t <= P u_t,  0 <= d_t <= P (1 - u_t),  0 <= s_t <= E
         s_T = s_0,  sum_t d_t <= cycles * E
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp


@dataclass(frozen=True)
class Battery:
    power_mw: float = 1.0
    energy_mwh: float = 2.0
    eta_charge: float = 0.94
    eta_discharge: float = 0.94
    soc0: float = 0.5  # fraction of energy_mwh, also required at the end of each day
    max_cycles_per_day: float = 1.0
    degradation_eur_per_mwh: float = 5.0


def optimise_day(prices: np.ndarray, bat: Battery | None = None) -> pd.DataFrame:
    bat = bat or Battery()
    T = len(prices)
    m = pulp.LpProblem("battery_day_ahead", pulp.LpMaximize)
    c = pulp.LpVariable.dicts("c", range(T), 0, bat.power_mw)
    d = pulp.LpVariable.dicts("d", range(T), 0, bat.power_mw)
    s = pulp.LpVariable.dicts("s", range(T), 0, bat.energy_mwh)
    u = pulp.LpVariable.dicts("u", range(T), cat="Binary")
    s0 = bat.soc0 * bat.energy_mwh
    m += pulp.lpSum(float(prices[t]) * (d[t] - c[t]) - bat.degradation_eur_per_mwh * d[t]
                    for t in range(T))
    for t in range(T):
        prev = s0 if t == 0 else s[t - 1]
        m += s[t] == prev + bat.eta_charge * c[t] - (1.0 / bat.eta_discharge) * d[t]
        m += c[t] <= bat.power_mw * u[t]
        m += d[t] <= bat.power_mw * (1 - u[t])
    m += s[T - 1] == s0
    m += pulp.lpSum(d[t] for t in range(T)) <= bat.max_cycles_per_day * bat.energy_mwh
    status = m.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"MILP not optimal: {pulp.LpStatus[status]}")
    return pd.DataFrame({
        "charge": [c[t].value() or 0.0 for t in range(T)],
        "discharge": [d[t].value() or 0.0 for t in range(T)],
        "soc": [s[t].value() or 0.0 for t in range(T)],
    })


def settle(schedule: pd.DataFrame, realised: np.ndarray, bat: Battery | None = None) -> float:
    """Cash P&L (EUR) of a schedule fixed in advance, settled at realised prices."""
    bat = bat or Battery()
    net = schedule["discharge"].to_numpy() - schedule["charge"].to_numpy()
    return float(np.sum(realised * net) - bat.degradation_eur_per_mwh * schedule["discharge"].sum())


def backtest_strategy(prices: pd.Series, forecast: pd.Series, bat: Battery | None = None) -> pd.Series:
    """Each day: optimise on the forecast, settle on the realised price. Returns daily P&L."""
    bat = bat or Battery()
    pnl = {}
    for day, y in prices.groupby(prices.index.date):
        f = forecast.loc[y.index].to_numpy()
        if np.isnan(f).any() or y.isna().any():
            continue
        pnl[pd.Timestamp(day)] = settle(optimise_day(f, bat), y.to_numpy(), bat)
    return pd.Series(pnl, name="pnl")


def risk_report(pnl: pd.Series, benchmark: pd.Series | None = None) -> dict:
    cum = pnl.cumsum()
    out = {
        "total_pnl_eur": float(pnl.sum()),
        "mean_daily_pnl_eur": float(pnl.mean()),
        "sharpe_annualised": float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(365)),
        "max_drawdown_eur": float((cum - cum.cummax()).min()),
        "var95_daily_eur": float(np.quantile(pnl, 0.05)),
        "cvar95_daily_eur": float(pnl[pnl <= np.quantile(pnl, 0.05)].mean()),
        "hit_rate": float((pnl > 0).mean()),
    }
    if benchmark is not None:
        ref = benchmark.loc[pnl.index].sum()
        out["capture_ratio_vs_perfect_foresight"] = float(pnl.sum() / ref)
    return out
