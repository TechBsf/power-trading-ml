"""Render README figures from results/ (run after `ptml run`)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

pred = pd.read_parquet("results/predictions.parquet")
pnl = pd.read_csv("results/battery_daily_pnl.csv", index_col=0, parse_dates=True)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

week = pred.loc["2025-04-07":"2025-04-13"]
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.fill_between(week.index, week["q10"], week["q90"], color="#9ecae1", alpha=0.6,
                label="80 % interval (LightGBM quantiles + conformal)")
ax.plot(week.index, week["price"], color="black", lw=1.6, label="Realised day-ahead price")
ax.plot(week.index, week["ensemble"], color="#d94801", lw=1.4, label="Ensemble forecast")
ax.plot(week.index, week["naive"], color="grey", lw=1, ls="--", label="Naive benchmark")
ax.axhline(0, color="grey", lw=0.5)
ax.set_ylabel("EUR/MWh")
ax.set_title("France day-ahead price, one out-of-sample week (April 2025)")
ax.legend(loc="upper left", fontsize=8, ncol=2, frameon=False)
fig.tight_layout()
fig.savefig("docs/forecast_week.png", dpi=130)

fig, ax = plt.subplots(figsize=(10, 3.6))
labels = {"perfect_foresight": "Perfect foresight (upper bound)", "ensemble": "Ensemble forecast",
          "lgbm": "LightGBM forecast", "naive": "Naive forecast"}
colors = {"perfect_foresight": "black", "ensemble": "#d94801", "lgbm": "#2171b5", "naive": "grey"}
for col in ["perfect_foresight", "ensemble", "lgbm", "naive"]:
    ax.plot(pnl.index, pnl[col].cumsum() / 1000, label=labels[col], color=colors[col], lw=1.4)
ax.set_ylabel("Cumulative P&L (kEUR)")
ax.set_title("1 MW / 2 MWh battery, MILP schedule fixed day-ahead, settled at realised prices")
ax.legend(loc="upper left", fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig("docs/battery_pnl.png", dpi=130)
print("ok")
