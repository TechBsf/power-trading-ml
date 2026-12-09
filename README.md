# power-trading-ml

[![CI](https://github.com/TechBsf/power-trading-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/TechBsf/power-trading-ml/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Forecast → optimise → backtest** on the French day-ahead power market (EPEX SPOT, bidding zone FR).

1. **Forecast** hourly day-ahead prices with machine learning and deep learning (LEAR, LightGBM, PyTorch MLP, ensemble), plus **probabilistic** forecasts (quantile regression + conformal calibration).
2. **Optimise** a grid-scale battery against each forecast with a **mixed-integer linear program** (MILP, PuLP/CBC).
3. **Backtest** both, walk-forward and out-of-sample: forecast accuracy with significance tests, and the P&L and risk of the battery strategy settled at realised prices.

Everything is plain Python, tested (pytest) and runs in CI. The real-data backtest is reproducible with one command from public data.

## At a glance

| | |
|---|---|
| **Result** | Out-of-sample over 25,541 hours (Jan 2024 – Dec 2026): the ensemble cuts MAE by **39 %** vs the naive benchmark (Diebold-Mariano p < 0.001). A 1 MW / 2 MWh battery scheduled on it captures **89.5 %** of the perfect-foresight P&L, **+13.2 k€** over a schedule built on the naive forecast. |
| **Try it** | `pip install -e ".[dev]"` then `pytest -q` and `ptml run --synthetic --test-start 2023-10-01` (offline), see [Reproduce](#reproduce) for real data |
| **Stack** | Python, pandas, scikit-learn (Lasso), LightGBM, PyTorch, conformal prediction, PuLP / CBC (MILP), pytest, GitHub Actions |

```mermaid
flowchart LR
    D[Public data<br/>EPEX prices, load, RES,<br/>TSO forecasts] --> F[Leakage-safe features<br/>gate closure D-1 12:00]
    F --> M[LEAR · LightGBM · MLP<br/>+ ensemble, quantiles<br/>+ conformal calibration]
    M --> B[MILP battery schedule<br/>on the forecast only]
    B --> S[Settlement at realised prices<br/>P&L, VaR, CVaR, drawdown]
    M --> E[Walk-forward scores<br/>MAE, pinball, DM test]
```

**What it shows**

- **Forecasting discipline**: walk-forward backtest with monthly recalibration, a no-look-ahead test, significance testing instead of a single error number.
- **Decision value, not only accuracy**: forecasts are judged by the money an optimised asset makes with them, settled at realised prices, with risk metrics.
- **Uncertainty**: calibrated P10 / P50 / P90 forecasts, with the measured coverage gap reported, not hidden.

## Results (out-of-sample, 1 Jan 2024 – 8 Dec 2026, 25,541 hours)

Monthly recalibration, no look-ahead (see [Leakage control](#leakage-control)).

### Point forecasts

| Model | MAE (€/MWh) | RMSE | sMAPE | rMAE vs naive | DM test vs naive (p) |
|---|---:|---:|---:|---:|---:|
| Naive (D-1 / D-7) | 26.58 | 40.09 | 64.4 % | 1.000 | – |
| LEAR (Lasso, one model per hour) | 21.45 | 36.42 | 50.1 % | 0.807 | < 0.001 |
| LightGBM | 18.97 | 29.56 | 48.2 % | 0.714 | < 0.001 |
| MLP (PyTorch) | 16.79 | 24.97 | 46.5 % | 0.632 | < 0.001 |
| **Ensemble (mean)** | **16.16** | **23.50** | **45.7 %** | **0.608** | < 0.001 |

The ensemble cuts the error by **39 %** against the standard naive benchmark. The gain is statistically significant under the Diebold-Mariano test (Ziel & Weron variant on daily loss differentials).

### Probabilistic forecasts

| Metric | Value |
|---|---:|
| Pinball loss P10 / P50 / P90 | 4.17 / 9.48 / 4.58 |
| Empirical coverage of the 80 % interval | 75.5 % |
| Mean width of the 80 % interval | 51.2 €/MWh |

Coverage is slightly below the 80 % target: the conformal step uses a 60-day calibration window, which reacts late to volatility regime changes. Adaptive conformal inference is the next step.

![Forecast week](docs/forecast_week.png)

### Battery arbitrage (1 MW / 2 MWh, 94 % one-way efficiency, 1 cycle/day, 5 €/MWh degradation)

Each day the MILP schedule is computed on the forecast only, then settled at the realised prices.

| Schedule built on | P&L (k€) | Capture vs perfect foresight | Mean of the 5 % worst days (€) | Worst day (€) | Max drawdown (€) | Days with a gain |
|---|---:|---:|---:|---:|---:|---:|
| Perfect foresight (upper bound) | 155.4 | 100 % | 26.9 | 0 | 0 | 99.9 % |
| Naive forecast | 125.9 | 81.0 % | −1.8 | −38.9 | −40 | 97.5 % |
| LightGBM forecast | 130.9 | 84.2 % | 7.0 | −158.7 | −159 | 99.0 % |
| **Ensemble forecast** | **139.1** | **89.5 %** | **13.1** | **−4.6** | **−5** | **99.6 %** |

Better forecasts are worth **+13.2 k€ (+10.5 %)** over the naive forecast on a 1 MW asset over the period. The gap to perfect foresight (16 k€) is the value still left to forecasting.

![Battery P&L](docs/battery_pnl.png)

## Method

**Data** (public, [Energy-Charts API](https://api.energy-charts.info), Fraunhofer ISE, CC BY 4.0): EPEX SPOT day-ahead prices for FR, realised load, wind, solar and nuclear output, and the TSO day-ahead forecasts of load, solar and onshore wind. Since 1 Oct 2025 the day-ahead auction clears in 15-minute products. Prices are averaged to hourly values to keep one grid over the whole history.

**Features**: calendar and French public holidays, price lags (D-1, D-2, D-3, D-7), the full 24-hour price profile of D-1, daily statistics and weekly volatility, lagged realised fundamentals, and the day-ahead forecasts of load, wind, solar and residual load for the delivery hour.

**Models**
- *LEAR*: Lasso (AIC-selected) per delivery hour on an asinh-transformed price, 1-year rolling window.
- *LightGBM*: gradient boosting with L1 loss, 3-year window. Quantile models for P10/P50/P90, with non-crossing enforced and calibrated by **conformalized quantile regression** (Romano et al., 2019).
- *MLP*: 2-layer PyTorch network, GELU, dropout, Huber loss, AdamW, 3-year window.
- Every model is trained on `asinh((p − median) / MAD)`, which stabilises the variance and handles **negative prices**. Predictions are clipped to the training range before inversion.

**Battery MILP**: charge, discharge and state-of-charge variables plus one binary per hour (no simultaneous charge and discharge). Constraints: power and energy limits, round-trip efficiency, end-of-day SoC equal to the start, daily cycle limit. Objective: revenue minus degradation cost.

### Leakage control

The auction for day D closes at 12:00 on D-1. Prices of D-1 are known then, realised fundamentals only up to the morning of D-1, and the TSO forecasts for D are published. `tests/test_features.py::test_no_lookahead` shocks every price from D onwards and every realised fundamental from 12:00 on D-1, then checks that the features of day D do not change.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q                                   # 14 tests, synthetic data, ~10 s
ptml run --synthetic --test-start 2023-10-01  # offline demo
ptml run --start 2020-01-01 --test-start 2024-01-01   # real data (~10 min download, ~7 min backtest)
python tools/plots.py                       # figures in docs/
```

The `Backtest on real data` workflow runs the same pipeline on GitHub Actions every month and uploads the results.

## Layout

```
src/ptml/
  data.py       public data download (rate-limited), hourly aggregation, synthetic generator
  features.py   leakage-safe feature engineering + naive benchmark
  models.py     LEAR, LightGBM (+ quantiles), PyTorch MLP, conformal calibration
  backtest.py   walk-forward with monthly recalibration, point and probabilistic scores
  battery.py    MILP battery dispatch, settlement, risk report (VaR, CVaR, drawdown)
  metrics.py    MAE, RMSE, sMAPE, pinball, coverage, Diebold-Mariano test
  cli.py        `ptml run`
results/        summary.json, point_metrics.csv, battery_daily_pnl.csv
```

## Limits and next steps

- Hourly averages hide the 15-minute shape since October 2025. A 15-minute model is the natural extension.
- The battery only trades day-ahead. Intraday re-optimisation and ancillary services (FCR, aFRR) add revenue but need their own price models.
- The schedule ignores forecast uncertainty. A stochastic or robust MILP built on the quantile forecasts is the next step.
- No exogenous fuel and carbon prices (TTF gas, EUA). They matter most in high-price regimes.

## References

- Lago, J., Marcjasz, G., De Schutter, B., Weron, R. (2021). *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark.* Applied Energy.
- Uniejewski, B., Weron, R., Ziel, F. (2018). *Variance stabilizing transformations for electricity spot price forecasting.* IEEE Transactions on Power Systems.
- Romano, Y., Patterson, E., Candès, E. (2019). *Conformalized quantile regression.* NeurIPS.

Data: Energy-Charts (Fraunhofer ISE), CC BY 4.0.
